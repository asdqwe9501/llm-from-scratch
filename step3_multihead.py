"""
Step 3: Multi-Head Attention
==============================
Step 2 대비 추가된 것:
  1. MultiHeadAttention: Head를 n_heads개 병렬로 실행 후 결과를 concat
  2. projection layer: concat 후 n_embd 차원으로 선형 변환

[왜 Multi-Head가 필요한가?]
단일 Head는 한 가지 "관점"에서만 집중합니다.
Multi-Head는 여러 관점(문법, 의미, 위치 등)을 동시에 학습합니다.

예시:
  head 1 → 주어-동사 관계 집중
  head 2 → 시제 관련 단어 집중
  head 3 → 감정/톤 관련 단어 집중
  head 4 → 근접한 위치 단어 집중

4개 head의 출력(각 16차원)을 이어 붙이면 64차원 → 원래 크기 유지.

[Projection layer]
concat 후 선형 변환을 거쳐 "head들의 정보를 통합"합니다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)

# ─────────────────────────────────────────
# 하이퍼파라미터
# ─────────────────────────────────────────
batch_size    = 32
block_size    = 64
max_iters     = 5000
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 64
n_heads       = 4    # ← 추가: head 수
# head_size = n_embd // n_heads = 16

# ─────────────────────────────────────────
# 데이터 로드 및 Tokenizer (Step 1,2와 동일)
# ─────────────────────────────────────────
with open('data/input.txt', 'r') as f:
    text = f.read()

chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for i, ch in enumerate(chars)}
encode     = lambda s: [stoi[c] for c in s]
decode     = lambda l: ''.join(itos[i] for i in l)

data       = torch.tensor(encode(text), dtype=torch.long)
n          = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

def get_batch(split):
    d  = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x  = torch.stack([d[i:i+block_size]     for i in ix])
    y  = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y   = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ─────────────────────────────────────────
# Head (Step 2와 동일)
# ─────────────────────────────────────────
class Head(nn.Module):

    def __init__(self, head_size: int):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C  = x.shape
        k        = self.key(x)
        q        = self.query(x)
        head_size = k.shape[-1]
        wei      = q @ k.transpose(-2, -1) * head_size**-0.5
        wei      = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei      = F.softmax(wei, dim=-1)
        v        = self.value(x)
        return wei @ v

# ─────────────────────────────────────────
# MultiHeadAttention ← 새로 추가
#
# [흐름]
#   입력 x: (B, T, n_embd)
#
#   1. n_heads개의 Head를 각각 실행
#      각 Head: (B, T, n_embd) → (B, T, head_size)
#
#   2. 모든 Head 출력을 마지막 차원으로 이어 붙임 (concat)
#      [h1(x), h2(x), h3(x), h4(x)] → (B, T, n_embd)
#      (head_size × n_heads = (n_embd//n_heads) × n_heads = n_embd)
#
#   3. Projection: 선형 변환으로 head들의 정보를 통합
#      (B, T, n_embd) → (B, T, n_embd)
# ─────────────────────────────────────────
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # concat 후 선형 변환: head들의 출력을 하나의 표현으로 통합
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        # 각 head를 독립적으로 실행 후 결과를 이어 붙임
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        out = self.proj(out)
        return out

# ─────────────────────────────────────────
# Language Model V3: MultiHeadAttention 적용
# ─────────────────────────────────────────
class LanguageModelV3(nn.Module):

    def __init__(self):
        super().__init__()
        head_size = n_embd // n_heads   # 64 // 4 = 16
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.sa                 = MultiHeadAttention(n_heads, head_size)  # ← 변경
        self.lm_head            = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.sa(x)
        logits  = self.lm_head(x)

        if targets is None:
            return logits, None

        B, T, C      = logits.shape
        logits_flat  = logits.view(B*T, C)
        targets_flat = targets.view(B*T)
        loss = F.cross_entropy(logits_flat, targets_flat)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :]
            probs     = F.softmax(logits, dim=-1)
            idx_next  = torch.multinomial(probs, num_samples=1)
            idx       = torch.cat([idx, idx_next], dim=1)
        return idx

# ─────────────────────────────────────────
# 학습
# ─────────────────────────────────────────
model     = LanguageModelV3().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"학습 시작 (device: {device})")
print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

for step in range(max_iters):
    if step % eval_interval == 0:
        losses = estimate_loss(model)
        print(f"step {step:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb  = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ─────────────────────────────────────────
# 텍스트 생성
# ─────────────────────────────────────────
print("\n" + "="*50)
print("생성된 텍스트 (Multi-Head Attention):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
