import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
import gzip
import json
import os
import math
from tqdm import tqdm
import gc
import warnings

warnings.filterwarnings('ignore')

config = {
    "block_size": 512,
    "batch_size": 16,
    "n_embed": 512,
    "n_head": 8,
    "n_layer": 8,
    "dropout": 0.1,
    "lr": 3e-4,
    "warmup_steps": 2000,
    "steps": 100000,
    "eval_interval": 500,
    "temperature": 0.7,
    "top_k": 40,
    "save_every": 1000,
    "keep_best": 3,
    "max_dialogues": 10000000,
    "use_amp": True,
    "grad_accum_steps": 4,
    "chunk_size": 100000,
}

SPECIAL_TOKENS = {
    '<BOS>': 0,
    '<EOS>': 1,
    '<Q>': 2,
    '<A>': 3,
    '<PAD>': 4,
}
NUM_SPECIAL = len(SPECIAL_TOKENS)

print("=" * 70)
print("ЗАПУСК ОПТИМИЗИРОВАННОГО ОБУЧЕНИЯ (BIG DATA)")
print("=" * 70)

print("\nПРОХОД 1: СБОР СИМВОЛОВ...")
all_chars = set()
total_dialogues = 0

with gzip.open("conversations.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in tqdm(f, desc="   Сканирование"):
        if config["max_dialogues"] and total_dialogues >= config["max_dialogues"]:
            break

        try:
            data = json.loads(line)
            conversation = data['conversation']
            lines = conversation.strip().split('\n')

            clean_lines = []
            for line in lines:
                line = line.strip()
                if line and len(line) > 2:
                    if line[0] in '—-•>':
                        line = line[1:].strip()
                    clean_lines.append(line)

            for j in range(0, len(clean_lines) - 1, 2):
                if j + 1 < len(clean_lines):
                    dialog = f"<BOS><Q>{clean_lines[j]}<A>{clean_lines[j + 1]}<EOS>"
                    for ch in dialog:
                        all_chars.add(ch)
                    total_dialogues += 1
                    if config["max_dialogues"] and total_dialogues >= config["max_dialogues"]:
                        break

        except Exception as e:
            continue

print(f"\n   Найдено диалогов: {total_dialogues:,}")
print(f"   Найдено символов: {len(all_chars):,}")

print("\nСОЗДАНИЕ СЛОВАРЯ...")

chars = sorted(list(all_chars))
for special_token in SPECIAL_TOKENS.keys():
    if special_token not in chars:
        chars.append(special_token)

vocab_size = len(chars) + NUM_SPECIAL

stoi = {ch: i + NUM_SPECIAL for i, ch in enumerate(chars)}
for token, idx in SPECIAL_TOKENS.items():
    stoi[token] = idx

itos = {idx: token for token, idx in stoi.items()}

print(f"   Размер словаря: {vocab_size}")

os.makedirs("cache", exist_ok=True)
with open("cache/vocab.json", "w", encoding="utf-8") as f:
    json.dump({
        'stoi': stoi,
        'itos': {str(k): v for k, v in itos.items()},
        'vocab_size': vocab_size,
        'special_tokens': SPECIAL_TOKENS
    }, f, ensure_ascii=False, indent=2)

print("\nПРОХОД 2: ТОКЕНИЗАЦИЯ И СОХРАНЕНИЕ")

token_file = open("cache/tokens.bin", "wb")
tokens_written = 0

with gzip.open("conversations.jsonl.gz", "rt", encoding="utf-8") as f:
    dialog_count = 0

    for line in tqdm(f, desc="   Токенизация"):
        if config["max_dialogues"] and dialog_count >= config["max_dialogues"]:
            break

        try:
            data = json.loads(line)
            conversation = data['conversation']
            lines = conversation.strip().split('\n')

            clean_lines = []
            for line in lines:
                line = line.strip()
                if line and len(line) > 2:
                    if line[0] in '—-•>':
                        line = line[1:].strip()
                    clean_lines.append(line)

            for j in range(0, len(clean_lines) - 1, 2):
                if j + 1 < len(clean_lines):
                    dialog = f"<BOS><Q>{clean_lines[j]}<A>{clean_lines[j + 1]}<EOS>"

                    tokens = [stoi[ch] for ch in dialog]
                    tokens_array = np.array(tokens, dtype=np.uint16)
                    token_file.write(tokens_array.tobytes())
                    tokens_written += len(tokens)

                    dialog_count += 1
                    if config["max_dialogues"] and dialog_count >= config["max_dialogues"]:
                        break

        except Exception as e:
            continue

token_file.close()
print(f"\n   Всего токенов: {tokens_written:,}")
print(f"   Всего диалогов: {dialog_count:,}")

print("\nЗАГРУЗКА ДАННЫХ В ПАМЯТЬ")

tokens_mmap = np.memmap("cache/tokens.bin", dtype=np.uint16, mode='r')
print(f"   Всего токенов в файле: {len(tokens_mmap):,}")

split_idx = int(0.9 * len(tokens_mmap))
train_size = split_idx
val_size = len(tokens_mmap) - split_idx

print(f"   Train токенов: {train_size:,}")
print(f"   Val токенов: {val_size:,}")

train_indices = np.arange(train_size - config["block_size"] - 1)
val_indices = np.arange(train_size, len(tokens_mmap) - config["block_size"] - 1)

print(f"   Train батчей: {len(train_indices):,}")
print(f"   Val батчей: {len(val_indices):,}")

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embed, n_head):
        super().__init__()
        assert n_embed % n_head == 0
        self.n_head = n_head
        self.n_embed = n_embed
        self.head_dim = n_embed // n_head

        self.c_attn = nn.Linear(n_embed, 3 * n_embed)
        self.c_proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(config['dropout'])

        self.register_buffer("bias", torch.tril(torch.ones(config["block_size"], config["block_size"]))
                             .view(1, 1, config["block_size"], config["block_size"]))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if hasattr(F, 'scaled_dot_product_attention'):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        y = self.dropout(y)
        return y

class MLP(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.c_fc = nn.Linear(n_embed, 4 * n_embed)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * n_embed, n_embed)
        self.dropout = nn.Dropout(config['dropout'])

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, n_embed, n_head):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embed)
        self.attn = CausalSelfAttention(n_embed, n_head)
        self.ln_2 = nn.LayerNorm(n_embed)
        self.mlp = MLP(n_embed)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class SmartGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, config["n_embed"])
        self.wpe = nn.Embedding(config["block_size"], config["n_embed"])
        self.drop = nn.Dropout(config['dropout'])

        self.blocks = nn.ModuleList([
            TransformerBlock(config["n_embed"], config["n_head"])
            for _ in range(config["n_layer"])
        ])

        self.ln_f = nn.LayerNorm(config["n_embed"])
        self.lm_head = nn.Linear(config["n_embed"], vocab_size, bias=False)

        self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= config["block_size"]

        tok_emb = self.wte(idx)
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

def get_batch(split):
    if split == 'train':
        indices = train_indices
        data = tokens_mmap
    else:
        indices = val_indices
        data = tokens_mmap

    ix = torch.randint(0, len(indices), (config["batch_size"],))

    batch_x = []
    batch_y = []

    for idx in ix:
        start = indices[idx]
        x = data[start:start + config["block_size"]]
        y = data[start + 1:start + config["block_size"] + 1]
        batch_x.append(torch.from_numpy(x.copy()).long())
        batch_y.append(torch.from_numpy(y.copy()).long())

    return torch.stack(batch_x).to(device), torch.stack(batch_y).to(device)

@torch.no_grad()
def estimate_loss():
    model.eval()
    losses = {}
    for split in ['train', 'val']:
        total_loss = 0
        for _ in range(50):
            x, y = get_batch(split)
            if config["use_amp"]:
                with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()
        losses[split] = total_loss / 50
    model.train()
    return losses

@torch.no_grad()
def generate(prompt, max_new_tokens=100, temperature=0.7, top_k=40):
    model.eval()

    if not any(token in prompt for token in ['<Q>', 'Вопрос:']):
        prompt = f"<BOS><Q>{prompt}<A>"

    context = torch.tensor([stoi.get(ch, SPECIAL_TOKENS['<PAD>']) for ch in prompt],
                           device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        if context.size(1) > config["block_size"]:
            context = context[:, -config["block_size"]:]

        if config["use_amp"]:
            with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                logits = model(context)
        else:
            logits = model(context)

        logits = logits[0, -1, :] / temperature

        if top_k > 0:
            top_k_val = min(top_k, vocab_size)
            indices_to_remove = logits < torch.topk(logits, top_k_val)[0][..., -1, None]
            logits[indices_to_remove] = float('-inf')

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, 1)

        if next_token.item() == SPECIAL_TOKENS['<EOS>']:
            break

        context = torch.cat([context, next_token.unsqueeze(0)], dim=1)

    response = ''.join([itos[t.item()] for t in context[0] if itos[t.item()] not in SPECIAL_TOKENS])

    if '<A>' in response:
        response = response.split('<A>')[-1].strip()
    elif 'Ответ:' in response:
        response = response.split('Ответ:')[-1].strip()

    return response

print("\n" + "=" * 70)
print("НАЧАЛО ОБУЧЕНИЯ")
print("=" * 70)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Используется устройство: {device}")

model = SmartGPT().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.1, betas=(0.9, 0.95))

def get_lr(step):
    if step < config["warmup_steps"]:
        return config["lr"] * (step + 1) / config["warmup_steps"]
    else:
        return config["lr"] * 0.5 * (1 + math.cos(
            math.pi * (step - config["warmup_steps"]) / (config["steps"] - config["warmup_steps"])))

if config["use_amp"] and torch.cuda.is_available():
    scaler = torch.amp.GradScaler('cuda')
    print("   Используется Mixed Precision Training (AMP)")
else:
    scaler = None

print(f"\nИНФОРМАЦИЯ:")
print(f"   Устройство: {device}")
print(f"   Параметров: {sum(p.numel() for p in model.parameters()):,}")
print(f"   Размер словаря: {vocab_size}")
print(f"   Диалогов: {dialog_count:,}")
print(f"   Токенов: {tokens_written:,}")
print()

best_val_loss = float('inf')
step = 0
pbar = tqdm(range(config["steps"]), desc="Обучение")

try:
    while step < config["steps"]:
        optimizer.zero_grad()

        for micro_step in range(config["grad_accum_steps"]):
            x, y = get_batch('train')

            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                    loss = loss / config["grad_accum_steps"]
                scaler.scale(loss).backward()
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                loss = loss / config["grad_accum_steps"]
                loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = get_lr(step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = get_lr(step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            optimizer.step()

        step += 1
        pbar.update(1)
        pbar.set_postfix({'loss': f'{loss.item() * config["grad_accum_steps"]:.4f}', 'lr': f'{lr:.2e}'})

        if step % config["eval_interval"] == 0:
            print(f"\nОценка на шаге {step}:")
            losses = estimate_loss()
            print(f"   Train Loss: {losses['train']:.4f}")
            print(f"   Val Loss: {losses['val']:.4f}")

            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                checkpoint = {
                    'step': step,
                    'model_state': model.state_dict(),
                    'val_loss': losses['val'],
                    'config': config,
                    'vocab_size': vocab_size,
                }
                torch.save(checkpoint, "besttttt_model.pth")
                print(f"   Новая лучшая модель! Loss: {losses['val']:.4f}")

                test_q = "Привет, как дела?"
                response = generate(test_q, max_new_tokens=30)
                print(f"   Тест: {response[:100]}")

            print()

except KeyboardInterrupt:
    print("\n\nОбучение прервано")

finally:
    print("\nСохранение модели...")
    torch.save({
        'model_state': model.state_dict(),
        'config': config,
        'vocab_size': vocab_size,
    }, "final_model.pth")
    print("Готово!")
