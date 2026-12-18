"""
Step 5: LayerNorm + Residual Connections + Block Stacking = Transformer
=========================================================================
Step 4 대비 추가된 것:
  1. Residual connections: x = x + sa(x), x = x + ffwd(x)
  2. LayerNorm (Pre-norm): 각 블록 입력을 정규화
  3. Block 클래스: Attention + FFN을 하나의 단위로 묶음
  4. n_layers개 Block 스태킹: 계층적 패턴 학습

[Residual Connection이란?]
여러 층을 쌓으면 gradient가 소실되거나 폭발하는 문제가 생깁니다.
Residual은 입력을 출력에 직접 더해주어 "고속도로"를 만듭니다:
  일반:   y = f(x)
  Residual: y = f(x) + x  ← 원본 x가 직접 더해짐
  → gradient가 깊은 층까지 직접 흐를 수 있음

[LayerNorm이란?]
각 토큰 벡터의 값을 평균 0, 표준편차 1로 정규화.
학습이 안정화되고 수렴이 빨라집니다.
Pre-norm(처리 전에 정규화): 현대 Transformer가 선호하는 방식.

[왜 블록을 쌓는가?]
1층: 간단한 패턴 학습 (인접 문자 관계)
2층: 1층의 출력을 입력으로 더 복잡한 패턴 학습
...n층: 계층적으로 더 추상적인 패턴을 표현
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
n_layers      = 4   # ← 추가: Transformer 블록 수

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
# Head (이전 단계와 동일)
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
# MultiHeadAttention (이전 단계와 동일)
# ─────────────────────────────────────────
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

# ─────────────────────────────────────────
# FeedForward (이전 단계와 동일)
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
# Block ← 새로 추가
#
# [흐름]
#   입력 x: (B, T, n_embd)
#
#   1. Self-Attention + Residual
#      x = x + sa(LayerNorm(x))
#      ↑       ↑
#      원본    처리된 정보 추가
#
#   2. FFN + Residual
#      x = x + ffwd(LayerNorm(x))
#
# Pre-norm: 처리 전에 LayerNorm → 학습 안정성 향상
#           (일부 옛날 구현은 처리 후에 norm, 이를 Post-norm이라 함)
# ─────────────────────────────────────────
class Block(nn.Module):

    def __init__(self, n_embd: int, n_heads: int):
        super().__init__()
        head_size  = n_embd // n_heads
        self.sa    = MultiHeadAttention(n_heads, head_size)
        self.ffwd  = FeedForward(n_embd)
        self.ln1   = nn.LayerNorm(n_embd)   # Attention 전 정규화
        self.ln2   = nn.LayerNorm(n_embd)   # FFN 전 정규화

    def forward(self, x):
        # Residual + Pre-norm
        x = x + self.sa(self.ln1(x))    # Attention: 토큰 간 정보 교환
        x = x + self.ffwd(self.ln2(x))  # FFN: 각 위치에서 정보 처리
        return x

# ─────────────────────────────────────────
# GPTLanguageModel ← Block을 n_layers개 쌓음
# ─────────────────────────────────────────
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        # n_layers개의 Block을 순서대로 쌓음
        self.blocks             = nn.Sequential(*[Block(n_embd, n_heads) for _ in range(n_layers)])
        # 마지막 LayerNorm: 최종 출력 정규화
        self.ln_f               = nn.LayerNorm(n_embd)
        self.lm_head            = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.blocks(x)   # n_layers개 Block 통과
        x       = self.ln_f(x)     # 최종 정규화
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
model     = GPTLanguageModel().to(device)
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
print("생성된 텍스트 (Full Transformer):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
print(decode(generated[0].tolist()))
