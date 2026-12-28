"""
korean_model.py: a GPT-like language model trained on Korean Wikipedia
=================================================================
Based on model.py. Changes:
  - data: data/korean.txt (articles from Korean Wikipedia)
  - n_embd: 64 -> 128 (more capacity for the larger vocabulary of 3305)
  - checkpoint: korean_model.pt

[English vs Korean]
  English (tinyshakespeare)
    vocab: 65 (letters + punctuation)
    data: 1,115,394 characters
    n_embd: 64

  Korean (Korean Wikipedia articles)
    vocab: 3305 (Hangul syllables + Chinese characters + punctuation + Latin letters)
    data: 1,480,014 characters
    n_embd: 128  <- increased to handle the larger vocabulary

[Character-level tokenizer for Korean]
  Works exactly as it does for English:
    '안' -> 0, '녕' -> 1, '하' -> 2 ...
  There are 11,172 possible Hangul syllables (가 to 힣),
  but only those that appear in the text are in the vocabulary.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)

# ─────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────
batch_size    = 32
block_size    = 64
max_iters     = 7000
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 128   # larger than English (64) because the vocabulary is about 50x larger
n_heads       = 4
n_layers      = 4
checkpoint    = 'korean_model.pt'

# ─────────────────────────────────────────
# Load data and tokenizer
# ─────────────────────────────────────────
with open('data/korean.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for i, ch in enumerate(chars)}
encode     = lambda s: [stoi[c] for c in s]
decode     = lambda l: ''.join(itos[i] for i in l)

print(f"vocab size: {vocab_size} ({vocab_size//65}x the 65 of English)")
print(f"data: {len(text):,} characters")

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
# Model components (same as model.py)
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

# Importing this file does not train. Training runs only with `python korean_model.py`.
if __name__ == "__main__":
    # ─────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────
    model     = GPTLanguageModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"\nTraining started (device: {device})")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  [note] English model (n_embd=64): 211,777")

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
    # Save checkpoint (including the vocabulary)
    # ─────────────────────────────────────────
    torch.save({'state_dict': model.state_dict(), 'stoi': stoi, 'itos': itos}, checkpoint)
    print(f"\nModel saved: {checkpoint}")

    # ─────────────────────────────────────────
    # Text generation
    # ─────────────────────────────────────────
    model.eval()
    context   = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=300)
    result    = decode(generated[0].tolist())

    print("\n" + "="*60)
    print("Generated text (Korean model):")
    print("="*60)
    # Also save to a file, in case the Windows console can't print Korean
    with open("korean_generated.txt", "w", encoding="utf-8") as f:
        f.write(result)
    print("Output saved -> korean_generated.txt")
    try:
        print(result)
    except UnicodeEncodeError:
        print("(can't print to this console - see korean_generated.txt)")
