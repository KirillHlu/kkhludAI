from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import torch
from model_handler import ModelHandler, InternetSearch, should_search_online, config
import logging
import sys
import os
import sqlite3
import hashlib
import secrets
from datetime import datetime, timedelta
from functools import wraps

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
app.permanent_session_lifetime = timedelta(days=7)
CORS(app)

model_handler = None
searcher = None

DATABASE_PATH = "chat_assistant.db"

def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP NULL,
                is_active BOOLEAN DEFAULT 1
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT UNIQUE NOT NULL,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                user_message TEXT NOT NULL,
                response TEXT NOT NULL,
                response_type TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            )
        """)

        conn.commit()
        logger.info("База данных SQLite инициализирована успешно")
        return True

    except Exception as e:
        logger.error(f"Ошибка инициализации БД: {e}")
        return False
    finally:
        conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def get_user_by_username(username):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        return dict(user) if user else None
    except Exception as e:
        logger.error(f"Ошибка получения пользователя: {e}")
        return None
    finally:
        conn.close()

def create_new_user(username, password):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        password_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash)
        )
        conn.commit()
        return True
    except Exception as e:
        logger.error(f"Ошибка создания пользователя: {e}")
        return False
    finally:
        conn.close()

def update_last_login(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?",
            (user_id,)
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Ошибка обновления last_login: {e}")
    finally:
        conn.close()

def create_new_chat(user_id, title):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        chat_id = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        cursor.execute(
            "INSERT INTO chats (chat_id, user_id, title) VALUES (?, ?, ?)",
            (chat_id, user_id, title)
        )
        conn.commit()
        return chat_id
    except Exception as e:
        logger.error(f"Ошибка создания чата: {e}")
        return None
    finally:
        conn.close()

def get_user_chats_list(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT chat_id, title, created_at,
                   (SELECT COUNT(*) FROM messages WHERE messages.chat_id = chats.id) as message_count
            FROM chats
            WHERE user_id = ?
            ORDER BY created_at DESC
        """, (user_id,))
        chats = cursor.fetchall()
        return [dict(chat) for chat in chats]
    except Exception as e:
        logger.error(f"Ошибка получения чатов: {e}")
        return []
    finally:
        conn.close()

def get_chat_by_id(chat_id, user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT id, chat_id, title, created_at, updated_at
            FROM chats
            WHERE chat_id = ? AND user_id = ?
        """, (chat_id, user_id))
        chat = cursor.fetchone()

        if chat:
            chat_dict = dict(chat)
            cursor.execute("""
                SELECT user_message, response, response_type, timestamp
                FROM messages
                WHERE chat_id = ?
                ORDER BY timestamp ASC
            """, (chat_dict['id'],))
            messages = cursor.fetchall()
            chat_dict['messages'] = [dict(msg) for msg in messages]
            return chat_dict

        return None
    except Exception as e:
        logger.error(f"Ошибка получения чата: {e}")
        return None
    finally:
        conn.close()

def delete_chat_by_id(chat_id, user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "DELETE FROM chats WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id)
        )
        conn.commit()
        return cursor.rowcount > 0
    except Exception as e:
        logger.error(f"Ошибка удаления чата: {e}")
        return False
    finally:
        conn.close()

def add_message_to_chat(chat_id, user_id, user_message, response, response_type):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT id FROM chats WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id)
        )
        result = cursor.fetchone()

        if not result:
            return False

        chat_internal_id = result[0]

        cursor.execute("""
            INSERT INTO messages (chat_id, user_message, response, response_type)
            VALUES (?, ?, ?, ?)
        """, (chat_internal_id, user_message, response, response_type))

        conn.commit()
        return True
    except Exception as e:
        logger.error(f"Ошибка добавления сообщения: {e}")
        return False
    finally:
        conn.close()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({'error': 'Unauthorized'}), 401
        return f(*args, **kwargs)
    return decorated_function

def init_model():
    global model_handler, searcher

    logger.info("=" * 60)
    logger.info("ЗАПУСК FLASK СЕРВЕРА С ИИ-ПОМОЩНИКОМ")
    logger.info("=" * 60)

    try:
        model_path = "best_model.pth"
        vocab_path = "cache/vocab.json"

        if not os.path.exists(model_path):
            logger.error(f"Файл модели не найден: {model_path}")
            return False

        if not os.path.exists(vocab_path):
            logger.error(f"Файл словаря не найден: {vocab_path}")
            return False

        model_handler = ModelHandler(model_path, vocab_path)
        searcher = InternetSearch()

        logger.info("Модель успешно загружена")
        logger.info(f"Устройство: {model_handler.device}")

        return True

    except Exception as e:
        logger.error(f"Ошибка при загрузке модели: {e}")
        return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/register', methods=['POST'])
def register():
    try:
        data = request.get_json()
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()

        if not username or not password:
            return jsonify({'error': 'Заполните все поля'}), 400

        if len(username) < 3:
            return jsonify({'error': 'Имя пользователя должно быть не менее 3 символов'}), 400

        if len(password) < 4:
            return jsonify({'error': 'Пароль должен быть не менее 4 символов'}), 400

        existing_user = get_user_by_username(username)
        if existing_user:
            return jsonify({'error': 'Пользователь уже существует'}), 400

        if create_new_user(username, password):
            return jsonify({'message': 'Регистрация успешна'}), 201
        else:
            return jsonify({'error': 'Ошибка при создании пользователя'}), 500

    except Exception as e:
        logger.error(f"Ошибка регистрации: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login():
    try:
        data = request.get_json()
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()

        user = get_user_by_username(username)

        if not user or user['password_hash'] != hash_password(password):
            return jsonify({'error': 'Неверное имя пользователя или пароль'}), 401

        session['user_id'] = user['id']
        session['username'] = user['username']
        session.permanent = True

        update_last_login(user['id'])

        return jsonify({
            'message': 'Вход выполнен успешно',
            'username': username
        }), 200

    except Exception as e:
        logger.error(f"Ошибка входа: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'message': 'Выход выполнен'}), 200

@app.route('/api/check_auth', methods=['GET'])
def check_auth():
    if 'user_id' in session:
        return jsonify({
            'authenticated': True,
            'username': session.get('username')
        }), 200
    return jsonify({'authenticated': False}), 200

@app.route('/api/chats', methods=['GET'])
@login_required
def get_chats():
    try:
        chats = get_user_chats_list(session['user_id'])
        return jsonify({'chats': chats}), 200
    except Exception as e:
        logger.error(f"Ошибка получения чатов: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats', methods=['POST'])
@login_required
def create_chat():
    try:
        data = request.get_json() or {}
        title = data.get('title', f'Чат от {datetime.now().strftime("%d.%m.%Y %H:%M")}')

        chat_id = create_new_chat(session['user_id'], title)

        if chat_id:
            return jsonify({'chat_id': chat_id, 'message': 'Чат создан'}), 201
        return jsonify({'error': 'Не удалось создать чат'}), 500
    except Exception as e:
        logger.error(f"Ошибка создания чата: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats/<chat_id>', methods=['GET'])
@login_required
def get_chat(chat_id):
    try:
        chat = get_chat_by_id(chat_id, session['user_id'])
        if chat:
            return jsonify({'chat': chat}), 200
        return jsonify({'error': 'Чат не найден'}), 404
    except Exception as e:
        logger.error(f"Ошибка загрузки чата: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats/<chat_id>', methods=['DELETE'])
@login_required
def delete_chat(chat_id):
    try:
        if delete_chat_by_id(chat_id, session['user_id']):
            return jsonify({'message': 'Чат удален'}), 200
        return jsonify({'error': 'Чат не найден'}), 404
    except Exception as e:
        logger.error(f"Ошибка удаления чата: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/chat', methods=['POST'])
@login_required
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        chat_id = data.get('chat_id')

        if not user_message:
            return jsonify({'error': 'Пустое сообщение'}), 400

        logger.info(f"Пользователь {session['username']}: {user_message}")

        if should_search_online(user_message):
            logger.info("Поиск в Википедии...")
            answer = searcher.search_wikipedia(user_message)

            if answer:
                response = answer
                response_type = "wikipedia"
            else:
                response = "Не удалось найти информацию. Попробуйте переформулировать вопрос."
                response_type = "error"
        else:
            logger.info("Генерация ответа нейросетью...")
            response = model_handler.generate_response(
                user_message,
                temperature=config.get('temperature', 0.7),
                max_new_tokens=config.get('max_new_tokens', 100)
            )
            response_type = "ai"

        logger.info(f"Ответ: {response[:100]}..." if len(response) > 100 else f"Ответ: {response}")

        if chat_id:
            add_message_to_chat(chat_id, session['user_id'], user_message, response, response_type)

        return jsonify({
            'response': response,
            'type': response_type
        })

    except Exception as e:
        logger.error(f"Ошибка в чате: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    try:
        conn = get_db_connection()
        conn.close()
        db_status = "ok"
    except Exception as e:
        db_status = "error"

    return jsonify({
        'status': 'ok',
        'model_loaded': model_handler is not None,
        'device': str(model_handler.device) if model_handler else None,
        'database': db_status
    })

if __name__ == '__main__':
    if not init_database():
        logger.error("Не удалось инициализировать базу данных")
        sys.exit(1)

    if init_model():
        port = int(os.environ.get('PORT', 5000))
        logger.info(f"Запуск сервера на http://localhost:{port}")
        print(f"\nСервер запущен! Откройте в браузере: http://localhost:{port}\n")
        app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
    else:
        logger.error("Не удалось инициализировать модель. Сервер не запущен.")
        sys.exit(1)