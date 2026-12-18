"""
Step 2: Single-Head Self-Attention + Positional Embedding
==========================================================
Step 1 대비 추가된 것:
  1. token_embedding → n_embd 차원 (vocab_size 대신)
  2. position_embedding: 위치 정보를 학습 가능한 임베딩으로 추가
  3. Head: Scaled dot-product self-attention (단일 헤드)
  4. lm_head: 최종 선형 레이어 (n_embd → vocab_size)

[왜 Attention이 필요한가?]
Bigram은 현재 문자 하나만 봅니다. 하지만 "The cat sat on the ___"에서
올바른 예측은 앞 문맥 전체를 봐야 합니다.

Attention은 "과거 토큰들 중 관련 있는 것에 집중해서 정보를 모으는" 방법입니다.

[Query / Key / Value]
  Q = "내가 찾고 있는 것"
  K = "나는 이런 정보를 가지고 있음"
  V = "실제 내용"

  score = Q @ K^T / sqrt(head_size)   ← 유사도 계산
  weight = softmax(masked_score)       ← 미래 차단 후 확률로 변환
  output = weight @ V                  ← 가중합

[Causal Mask]
  훈련 시 미래 토큰을 보면 안 됨 → 상삼각 행렬을 -inf로 마스킹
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
n_embd        = 64   # 임베딩 차원 (Step 1과 달리 vocab_size가 아닌 별도 차원)

# ─────────────────────────────────────────
# 데이터 로드 및 Tokenizer (Step 1과 동일)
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
# Head: Single-Head Self-Attention
#
# [흐름]
#   입력 x: (B, T, n_embd)
#
#   1. 각 토큰을 Q, K, V 세 가지 벡터로 변환
#      Q = x @ W_Q  → "내가 찾는 것"
#      K = x @ W_K  → "나는 이런 정보가 있음"
#      V = x @ W_V  → "실제 내용"
#
#   2. 유사도 점수 계산 (내적)
#      wei = Q @ K^T / sqrt(head_size)
#      → (B, T, T): i번째 토큰이 j번째 토큰을 얼마나 봐야 하는가
#
#   3. Causal mask: 미래 토큰 차단
#      wei[i][j] = -inf  if j > i  (미래는 볼 수 없음)
#      wei = softmax(wei)           (확률로 변환)
#
#   4. V를 가중합
#      out = wei @ V  → 관련 있는 과거 토큰 정보를 모음
# ─────────────────────────────────────────
class Head(nn.Module):

    def __init__(self, head_size: int):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # tril: 하삼각 행렬 (미래를 가리기 위한 마스크)
        # register_buffer: 학습 파라미터는 아니지만 모델과 함께 저장
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Scaled dot-product attention
        # scale: head_size의 제곱근으로 나눔 → 값이 너무 커지지 않게
        # (너무 크면 softmax 후 하나의 값만 1에 가까워져서 학습이 어려움)
        head_size = k.shape[-1]
        wei = q @ k.transpose(-2, -1) * head_size**-0.5  # (B, T, T)

        # Causal mask: 현재 위치 이후는 -inf → softmax 후 0이 됨
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)  # (B, T, T) — 각 행의 합 = 1

        # Value 가중합
        v   = self.value(x)   # (B, T, head_size)
        out = wei @ v          # (B, T, head_size)
        return out

# ─────────────────────────────────────────
# Language Model V2: Embedding + Head + lm_head
#
# Step 1 대비 변경:
#   - token_embedding: vocab_size → n_embd (더 작은 차원으로 임베딩)
#   - position_embedding 추가: 위치 정보를 학습 가능한 벡터로
#   - sa_head: Self-Attention Head
#   - lm_head: n_embd → vocab_size (다시 vocab 크기로)
#
# [Position Embedding이 왜 필요한가?]
#   Attention은 "어떤 토큰"인지만 보고, "어디에 있는지"는 모릅니다.
#   "cat sat" vs "sat cat"은 같은 단어지만 의미가 다릅니다.
#   위치 임베딩을 더해줌으로써 모델이 순서를 학습할 수 있습니다.
# ─────────────────────────────────────────
class LanguageModelV2(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)  # ← 추가
        self.sa_head            = Head(n_embd)                       # ← 추가
        self.lm_head            = nn.Linear(n_embd, vocab_size)     # ← 추가

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # 토큰 임베딩 + 위치 임베딩을 합산
        tok_emb = self.token_embedding(idx)                              # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=device))  # (T, n_embd)
        x       = tok_emb + pos_emb  # (B, T, n_embd) — 브로드캐스팅으로 합산

        # Self-Attention
        x = self.sa_head(x)   # (B, T, n_embd)

        # 최종 분류: n_embd → vocab_size
        logits = self.lm_head(x)  # (B, T, vocab_size)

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
            # block_size를 초과하면 오래된 토큰 제거 (position embedding 범위 초과 방지)
            idx_cond   = idx[:, -block_size:]
            logits, _  = self(idx_cond)
            logits     = logits[:, -1, :]
            probs      = F.softmax(logits, dim=-1)
            idx_next   = torch.multinomial(probs, num_samples=1)
            idx        = torch.cat([idx, idx_next], dim=1)
        return idx

# ─────────────────────────────────────────
# 학습
# ─────────────────────────────────────────
model     = LanguageModelV2().to(device)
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
print("생성된 텍스트 (Single-Head Attention):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
