"""
Step 4: Feed-Forward Network (FFN)
====================================
Added since Step 3:
  1. FeedForward: a nonlinear transform applied at each token position independently

[Why do we need a feed-forward network?]
Attention decides which tokens to look at, and how much.
Making use of the gathered information needs a separate step.

The FFN works on each token position independently:
  - input: one token's n_embd-dimensional vector
  - output: a vector of the same size after a nonlinear transform
  - the same weights are shared across the sequence (position-wise)

[Structure]
  Linear(n_embd → 4*n_embd) → GELU → Linear(4*n_embd → n_embd)

  Why expand by 4× and then shrink back:
  a nonlinear transform in a wider space can express more complex patterns

[GELU vs ReLU]
  ReLU(x) = max(0, x)         ← simple; negatives always become 0
  GELU(x) = x * Φ(x)         ← smooth nonlinearity, used in GPT-2
  GELU is smooth around 0 and still passes a small gradient for negative inputs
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
max_iters     = 5000
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 64
n_heads       = 4

# ─────────────────────────────────────────
# Load data and tokenizer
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
# Head (same as Steps 2 and 3)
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
# MultiHeadAttention (same as Step 3)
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
# FeedForward ← new
#
# [Flow]
#   input x: (B, T, n_embd)
#   → Linear: (B, T, 4*n_embd)   expand to a wider space
#   → GELU:   nonlinearity        express complex patterns
#   → Linear: (B, T, n_embd)     compress to the original size
#   output: (B, T, n_embd)
#
# Important: the FFN processes each token position independently.
#       Exchanging information between tokens is attention's job.
#       The FFN "digests" the gathered information at each position.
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
        self.ffwd               = FeedForward(n_embd)   # ← added
        self.lm_head            = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.sa(x)      # Attention: exchange information between tokens
        x       = self.ffwd(x)    # FFN: process information at each position ← added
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
# Training
# ─────────────────────────────────────────
model     = LanguageModelV4().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"Training started (device: {device})")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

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
# Text generation
# ─────────────────────────────────────────
print("\n" + "="*50)
print("Generated text (multi-head + FFN):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
