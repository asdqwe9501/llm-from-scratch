"""
korean_model.py: 한국어 위키피디아로 학습하는 GPT-like 언어 모델
=================================================================
model.py 기반. 변경 사항:
  - 데이터: data/korean.txt (한국어 위키피디아 알찬 글)
  - n_embd: 64 -> 128 (vocab 3305로 커져서 표현력 보완)
  - checkpoint: korean_model.pt

[영어 vs 한국어 비교]
  영어 (tinyshakespeare)
    vocab: 65자 (알파벳 + 구두점)
    데이터: 1,115,394자
    n_embd: 64

  한국어 (위키피디아 알찬 글)
    vocab: 3305자 (한글 음절 + 한자 + 구두점 + 영문)
    데이터: 1,480,014자
    n_embd: 128  <- 큰 vocab을 처리하기 위해 증가

[한국어 character-level 토크나이저]
  영어와 완전히 동일한 방식:
    '안' -> 0, '녕' -> 1, '하' -> 2 ...
  다만 한글 음절(가~힣)이 11,172개 가능하지만,
  실제 텍스트에 등장하는 것만 vocab에 포함됩니다.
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
max_iters     = 7000
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 128   # 영어(64)보다 크게 — vocab이 약 50배 더 크므로
n_heads       = 4
n_layers      = 4
checkpoint    = 'korean_model.pt'

# ─────────────────────────────────────────
# 데이터 로드 및 Tokenizer
# ─────────────────────────────────────────
with open('data/korean.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for i, ch in enumerate(chars)}
encode     = lambda s: [stoi[c] for c in s]
decode     = lambda l: ''.join(itos[i] for i in l)

print(f"vocab size: {vocab_size} (영어 65 대비 {vocab_size//65}배)")
print(f"데이터: {len(text):,}자")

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
# 모델 컴포넌트 (model.py와 동일)
# ─────────────────────────────────────────

class Head(nn.Module):
    def __init__(self, head_size):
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
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_heads):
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
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs     = F.softmax(logits[:, -1, :], dim=-1)
            idx       = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx

# import할 때는 학습하지 않고, `python korean_model.py`로 실행할 때만 학습합니다.
if __name__ == "__main__":
    # ─────────────────────────────────────────
    # 학습
    # ─────────────────────────────────────────
    model     = GPTLanguageModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"\n학습 시작 (device: {device})")
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  [참고] 영어 모델(n_embd=64): 211,777개")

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
    # 체크포인트 저장 (vocab 포함)
    # ─────────────────────────────────────────
    torch.save({'state_dict': model.state_dict(), 'stoi': stoi, 'itos': itos}, checkpoint)
    print(f"\n모델 저장 완료: {checkpoint}")

    # ─────────────────────────────────────────
    # 텍스트 생성
    # ─────────────────────────────────────────
    model.eval()
    context   = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=300)
    result    = decode(generated[0].tolist())

    print("\n" + "="*60)
    print("생성된 텍스트 (한국어 모델):")
    print("="*60)
    # Windows 콘솔 인코딩 이슈 대비: 파일로도 저장
    with open("korean_generated.txt", "w", encoding="utf-8") as f:
        f.write(result)
    print("생성 결과 -> korean_generated.txt 에 저장됨")
    try:
        print(result)
    except UnicodeEncodeError:
        print("(콘솔 출력 불가 - korean_generated.txt 파일 확인)")
