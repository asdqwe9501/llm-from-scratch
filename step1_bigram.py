"""
Step 1: Bigram Language Model
=============================
가장 단순한 언어 모델: 현재 문자 하나만 보고 다음 문자를 예측.

이 파일에서 배우는 것:
- Character-level tokenizer (문자 → 숫자 변환)
- Embedding table (각 문자의 "다음 문자 점수표")
- Cross-entropy loss (예측이 얼마나 틀렸는지)
- 학습 루프 (AdamW optimizer)
- 텍스트 생성 (확률적 샘플링)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)

# ─────────────────────────────────────────
# 하이퍼파라미터
# ─────────────────────────────────────────
batch_size   = 32   # 한 번에 학습할 시퀀스 수
block_size   = 64   # 한 시퀀스의 최대 길이 (context window)
max_iters    = 5000 # 총 학습 횟수
eval_interval = 500 # 몇 step마다 loss를 출력할지
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters   = 200  # loss 추정에 사용할 배치 수

# ─────────────────────────────────────────
# 데이터 로드
# ─────────────────────────────────────────
with open('data/input.txt', 'r') as f:
    text = f.read()

# ─────────────────────────────────────────
# Tokenizer: 문자 ↔ 숫자 변환
#
# [개념]
# 컴퓨터는 문자를 직접 처리할 수 없어서 숫자로 바꿉니다.
# 텍스트에 등장하는 고유 문자를 모아서 사전(vocab)을 만들고,
# 각 문자에 번호를 붙입니다.
#
# 예시:
#   vocab = ['a', 'b', 'c', ...]
#   stoi  = {'a': 0, 'b': 1, 'c': 2, ...}
#   itos  = {0: 'a', 1: 'b', 2: 'c', ...}
#   encode("hello") → [h의번호, e의번호, l의번호, l의번호, o의번호]
#   decode([...])   → "hello"
# ─────────────────────────────────────────
chars     = sorted(set(text))          # 텍스트에 등장하는 고유 문자들
vocab_size = len(chars)                # 셰익스피어 텍스트: 약 65개
stoi      = {ch: i for i, ch in enumerate(chars)}  # 문자 → 숫자
itos      = {i: ch for i, ch in enumerate(chars)}  # 숫자 → 문자

def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]

def decode(l: list[int]) -> str:
    return ''.join(itos[i] for i in l)

print(f"vocab size: {vocab_size}")
print(f"예시 encode: {encode('Hello')}")
print(f"예시 decode: {decode(encode('Hello'))}")

# ─────────────────────────────────────────
# 데이터 분할 및 배치 함수
#
# [개념]
# 전체 텍스트를 train(90%) / val(10%)로 분할.
# get_batch()는 랜덤한 위치에서 block_size 길이의 시퀀스를 꺼냅니다.
#
# 예시 (block_size=4):
#   텍스트: "Hello World"
#   x = "Hell"  → 모델 입력
#   y = "ello"  → 정답 (x를 한 칸 오른쪽으로 민 것)
#
#   즉, 모델은 각 위치에서 "다음 문자"를 맞혀야 합니다:
#   'H' → 'e', 'e' → 'l', 'l' → 'l', 'l' → 'o'
# ─────────────────────────────────────────
data  = torch.tensor(encode(text), dtype=torch.long)
n     = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

def get_batch(split: str):
    d   = train_data if split == 'train' else val_data
    ix  = torch.randint(len(d) - block_size, (batch_size,))  # 랜덤 시작점들
    x   = torch.stack([d[i:i+block_size]   for i in ix])    # (B, T) 입력
    y   = torch.stack([d[i+1:i+block_size+1] for i in ix])  # (B, T) 정답
    return x.to(device), y.to(device)

# ─────────────────────────────────────────
# Loss 추정 함수 (학습에 쓰이지 않고 모니터링용)
# ─────────────────────────────────────────
@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ─────────────────────────────────────────
# Bigram Language Model
#
# [개념]
# 임베딩 테이블 = vocab_size × vocab_size 크기의 행렬
# 각 행은 "현재 문자가 이 문자일 때, 다음 문자별 점수(logits)"
#
# 예시:
#   token_embedding_table[5] = [0.1, -0.3, 2.1, ...]
#   → 현재 문자가 5번 문자일 때, 다음 문자로 각각이 올 점수
#   → softmax 후 확률로 변환해서 샘플링
#
# forward():
#   입력 idx (B, T) → 각 위치의 logits 추출 → loss 계산
#
# generate():
#   시작 문자에서 출발해 max_new_tokens개 문자를 순서대로 생성
# ─────────────────────────────────────────
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size: int):
        super().__init__()
        # vocab_size × vocab_size 임베딩 테이블
        # 행 = 현재 문자, 열 = 다음 문자 점수 (logits)
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) — 각 위치의 토큰 번호
        # logits: (B, T, vocab_size) — 각 위치에서 다음 토큰 점수
        logits = self.token_embedding_table(idx)

        if targets is None:
            return logits, None

        # Cross-entropy loss 계산
        # (B, T, C) → (B*T, C)로 reshape (PyTorch가 요구하는 형태)
        B, T, C = logits.shape
        logits_flat  = logits.view(B*T, C)
        targets_flat = targets.view(B*T)
        loss = F.cross_entropy(logits_flat, targets_flat)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        # idx: (B, T) — 현재까지의 문자 시퀀스
        for _ in range(max_new_tokens):
            # 마지막 문자만 보는 것이 Bigram의 핵심
            logits, _ = self(idx[:, -1:])      # (B, 1, vocab_size)
            logits     = logits[:, -1, :]       # (B, vocab_size)
            probs      = F.softmax(logits, dim=-1)
            idx_next   = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx        = torch.cat([idx, idx_next], dim=1)         # (B, T+1)
        return idx

# ─────────────────────────────────────────
# 학습
# ─────────────────────────────────────────
model     = BigramLanguageModel(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"\n학습 시작 (device: {device})")
print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

for step in range(max_iters):

    # 주기적으로 train/val loss 출력
    if step % eval_interval == 0:
        losses = estimate_loss(model)
        print(f"step {step:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # 배치 학습
    xb, yb  = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ─────────────────────────────────────────
# 텍스트 생성
# ─────────────────────────────────────────
print("\n" + "="*50)
print("생성된 텍스트 (Bigram 모델):")
print("="*50)
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # '\n'에서 시작
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
