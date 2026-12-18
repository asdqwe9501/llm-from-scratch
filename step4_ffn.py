"""
Step 4: Feed-Forward Network (FFN)
====================================
Step 3 대비 추가된 것:
  1. FeedForward: 각 토큰 위치에서 독립적으로 비선형 변환

[왜 FFN이 필요한가?]
Attention은 "어떤 토큰을 얼마나 봐야 하는가"를 결정합니다.
하지만 모은 정보를 "어떻게 활용할지"는 별도의 처리가 필요합니다.

FFN은 각 토큰 위치에서 독립적으로 작동합니다:
  - 입력: 한 토큰의 n_embd 차원 벡터
  - 출력: 같은 차원이지만 비선형 변환된 벡터
  - 전체 시퀀스에 동일한 가중치를 공유 (position-wise)

[구조]
  Linear(n_embd → 4*n_embd) → GELU → Linear(4*n_embd → n_embd)

  4×로 넓혔다가 다시 줄이는 이유:
  넓은 공간에서 비선형 변환 → 복잡한 패턴 표현 가능

[GELU vs ReLU]
  ReLU(x) = max(0, x)         ← 단순, 음수는 무조건 0
  GELU(x) = x * Φ(x)         ← 부드러운 비선형, GPT-2에서 사용
  학습이 더 안정적이고 성능이 좋아 현대 모델에서 선호됨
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
n_heads       = 4

# ─────────────────────────────────────────
# 데이터 로드 및 Tokenizer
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
# Head (Step 2,3과 동일)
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
# MultiHeadAttention (Step 3과 동일)
# ─────────────────────────────────────────
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)

# ─────────────────────────────────────────
# FeedForward ← 새로 추가
#
# [흐름]
#   입력 x: (B, T, n_embd)
#   → Linear: (B, T, 4*n_embd)   넓은 공간으로 확장
#   → GELU:   비선형 활성화       복잡한 패턴 표현
#   → Linear: (B, T, n_embd)     원래 차원으로 압축
#   출력: (B, T, n_embd)
#
# 중요: FFN은 각 토큰 위치를 독립적으로 처리합니다.
#       토큰 간 정보 교환은 Attention의 역할.
#       FFN은 모은 정보를 각 위치에서 "소화"하는 역할.
# ─────────────────────────────────────────
class FeedForward(nn.Module):

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)

# ─────────────────────────────────────────
# Language Model V4: MultiHeadAttention + FeedForward
# ─────────────────────────────────────────
class LanguageModelV4(nn.Module):

    def __init__(self):
        super().__init__()
        head_size = n_embd // n_heads
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.sa                 = MultiHeadAttention(n_heads, head_size)
        self.ffwd               = FeedForward(n_embd)   # ← 추가
        self.lm_head            = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.sa(x)      # Attention: 토큰 간 정보 교환
        x       = self.ffwd(x)    # FFN: 각 위치에서 정보 처리 ← 추가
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
model     = LanguageModelV4().to(device)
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
print("생성된 텍스트 (MultiHead + FFN):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
