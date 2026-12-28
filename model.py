"""
model.py: 완성된 GPT-like Language Model
==========================================
Step 5의 클린 통합 버전.
학습, 저장, 로드, 텍스트 생성 전체 파이프라인 포함.

구조 요약:
  토큰 임베딩 + 위치 임베딩
  → n_layers개의 Block
     (각 Block = MultiHeadAttention + FFN, 각각 LayerNorm + Residual)
  → 최종 LayerNorm
  → Linear (n_embd → vocab_size)
  → 텍스트 생성

단계별 성능 비교:
  step1_bigram.py      : val loss ~3.3  (한 문자만 봄)
  step2_attention.py   : val loss ~2.5  (single-head attention 추가)
  step3_multihead.py   : val loss ~2.3  (multi-head attention)
  step4_ffn.py         : val loss ~2.2  (FFN 추가)
  step5_transformer.py : val loss ~1.9  (LayerNorm + Residual + 4 blocks)
  model.py             : val loss ~1.9  (동일 구조, 클린 버전)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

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
n_layers      = 4
checkpoint    = 'model.pt'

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
# 모델 컴포넌트
# ─────────────────────────────────────────

class Head(nn.Module):
    """Single-head scaled dot-product self-attention."""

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
        return wei @ self.value(x)


class MultiHeadAttention(nn.Module):
    """n개의 Head를 병렬 실행 후 concat."""

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class FeedForward(nn.Module):
    """각 토큰 위치에서 독립적으로 작동하는 비선형 변환."""

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer 블록: MultiHeadAttention + FFN, 각각 LayerNorm + Residual."""

    def __init__(self, n_embd: int, n_heads: int):
        super().__init__()
        head_size = n_embd // n_heads
        self.sa   = MultiHeadAttention(n_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    """완성된 GPT-like 언어 모델.

    참고: 프로덕션 Transformer는 보통 Attention/FFN 뒤에 Dropout을 추가합니다.
    (Head.forward의 wei 뒤, FeedForward.net의 마지막 Linear 뒤)
    교육 목적으로 여기서는 생략했지만, 큰 모델/데이터에서는 과적합 방지에 중요합니다.
    """

    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks             = nn.Sequential(*[Block(n_embd, n_heads) for _ in range(n_layers)])
        self.ln_f               = nn.LayerNorm(n_embd)
        self.lm_head            = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = self.ln_f(self.blocks(tok_emb + pos_emb))
        logits  = self.lm_head(x)

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs     = F.softmax(logits[:, -1, :], dim=-1)
            idx       = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

# import할 때는 학습하지 않고, `python model.py`로 실행할 때만 학습합니다.
if __name__ == "__main__":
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
    # 체크포인트 저장
    # vocab(stoi, itos)도 함께 저장: 다른 환경에서 로드할 때 필요
    # ─────────────────────────────────────────
    torch.save({'state_dict': model.state_dict(), 'stoi': stoi, 'itos': itos}, checkpoint)
    print(f"\n모델 저장 완료: {checkpoint}")

    # ─────────────────────────────────────────
    # 체크포인트 로드 후 텍스트 생성
    # ─────────────────────────────────────────
    ckpt   = torch.load(checkpoint, map_location=device, weights_only=False)
    stoi   = ckpt['stoi']
    itos   = ckpt['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join(itos[i] for i in l)

    model2 = GPTLanguageModel().to(device)
    model2.load_state_dict(ckpt['state_dict'])
    model2.eval()
    print(f"모델 로드 완료: {checkpoint}")

    print("\n" + "="*60)
    print("생성된 텍스트 (로드된 모델, 500 tokens):")
    print("="*60)
    context   = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model2.generate(context, max_new_tokens=500)
    print(decode(generated[0].tolist()))
