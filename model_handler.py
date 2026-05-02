import torch
import torch.nn as nn
from torch.nn import functional as F
import json
import math
import requests
import re
from urllib.parse import quote

config = {
    "block_size": 512,
    "n_embed": 512,
    "n_head": 8,
    "n_layer": 8,
    "dropout": 0.1,
    "temperature": 0.4,
    "top_k": 40,
    "max_new_tokens": 100,
}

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
    def __init__(self, vocab_size):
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

class InternetSearch:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def search_wikipedia(self, query):
        try:
            cleanup_phrases_str = "что такое,кто такой,что значит,что означает,определение,объясните,расскажите о,как приготовить,расскажи рецепт"
            cleanup_phrases = cleanup_phrases_str.split(",")

            pattern = r'^(' + '|'.join(re.escape(p) for p in cleanup_phrases) + r')\s+'
            clean_query = re.sub(pattern, '', query.lower())
            clean_query = clean_query.strip()

            if not clean_query:
                clean_query = query

            url = "https://ru.wikipedia.org/api/rest_v1/page/summary/" + quote(clean_query)
            response = self.session.get(url, timeout=8)

            if response.status_code == 200:
                data = response.json()
                if 'extract' in data:
                    extract = data['extract']
                    extract = re.sub(r'\[[0-9]+\]', '', extract)
                    if len(extract) > 800:
                        extract = extract[:800] + "..."
                    return f"{data.get('title', clean_query)}\n\n{extract}"

            search_url = "https://ru.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'list': 'search',
                'srsearch': clean_query,
                'format': 'json',
                'utf8': 1,
                'srlimit': 1
            }

            response = self.session.get(search_url, params=params, timeout=8)
            data = response.json()

            for page in data.get('query', {}).get('search', []):
                content_url = "https://ru.wikipedia.org/api/rest_v1/page/summary/" + quote(page['title'])
                content_resp = self.session.get(content_url, timeout=8)
                if content_resp.status_code == 200:
                    content_data = content_resp.json()
                    if 'extract' in content_data:
                        extract = content_data['extract']
                        extract = re.sub(r'\[[0-9]+\]', '', extract)
                        if len(extract) > 800:
                            extract = extract[:800] + "..."
                        return f"{page['title']}\n\n{extract}"

            return None
        except Exception as e:
            print(f"Ошибка Википедии: {e}")
            return None

class ModelHandler:
    def __init__(self, model_path, vocab_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)

        self.stoi = vocab_data['stoi']
        self.itos = {int(k): v for k, v in vocab_data['itos'].items()}
        vocab_size = vocab_data['vocab_size']
        self.special_tokens = vocab_data.get('special_tokens', {
            '<BOS>': 0, '<EOS>': 1, '<Q>': 2, '<A>': 3, '<PAD>': 4
        })

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = SmartGPT(vocab_size)

        if 'model_state' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate_response(self, prompt, temperature=0.7, max_new_tokens=100, top_k=40):
        prompt = f"<BOS><Q>{prompt}<A>"

        context = []
        for ch in prompt:
            if ch in self.stoi:
                context.append(self.stoi[ch])
            else:
                context.append(self.special_tokens.get('<PAD>', 4))

        context = torch.tensor(context, device=self.device).unsqueeze(0)

        for _ in range(max_new_tokens):
            if context.size(1) > config["block_size"]:
                context = context[:, -config["block_size"]:]

            logits = self.model(context)
            logits = logits[0, -1, :] / temperature

            if top_k > 0:
                top_k_val = min(top_k, len(logits))
                top_k_logits, _ = torch.topk(logits, top_k_val)
                indices_to_remove = logits < top_k_logits[..., -1, None]
                logits[indices_to_remove] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            if next_token.item() == self.special_tokens.get('<EOS>', 1):
                break

            if len(context[0]) > 50 and next_token.item() == self.stoi.get('.', 0):
                break

            context = torch.cat([context, next_token.unsqueeze(0)], dim=1)

        response = ''
        for t in context[0]:
            token = self.itos[t.item()]
            if token not in self.special_tokens:
                response += token

        if '<A>' in response:
            response = response.split('<A>')[-1].strip()

        response = response.replace('<EOS>', '').replace('<BOS>', '').replace('<Q>', '').strip()

        if len(response) > 200:
            response = response[:200] + "..."

        return response if response else "Извините, я не могу ответить."

def should_search_online(query):
    query_lower = query.lower()

    search_phrases_str = "что такое,кто такой,что значит,что означает,определение,объясните,расскажите о,что вы знаете о,как приготовить,расскажи рецепт,как сделать,пошаговый рецепт,инструкция,руководство,почему,зачем"
    search_phrases = search_phrases_str.split(",")

    for phrase in search_phrases:
        pattern = r'^' + re.escape(phrase) + r'\s'
        if re.match(pattern, query_lower):
            return True

    return False