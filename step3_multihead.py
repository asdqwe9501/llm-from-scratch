"""
Step 3: Multi-Head Attention
==============================
Added since Step 2:
  1. MultiHeadAttention: run n_heads heads in parallel and concatenate the results
  2. projection layer: linear transform to n_embd dimensions after concatenation

[Why do we need multiple heads?]
A single head attends in only one way.
Multiple heads can learn several views (grammar, meaning, position, ...) at once.

For intuition only (nobody assigns these roles; training decides them):
  head 1 → subject-verb relations
  head 2 → words related to tense
  head 3 → words related to emotion or tone
  head 4 → nearby positions

Joining the outputs of 4 heads (16 dimensions each) gives 64, the original size.

[Projection layer]
A linear transform after concatenation combines information across heads.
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
n_heads       = 4    # ← added: number of heads
# head_size = n_embd // n_heads = 16

# ─────────────────────────────────────────
# Load data and tokenizer (same as Steps 1 and 2)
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
# Head (same as Step 2)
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
# MultiHeadAttention ← new
#
# [Flow]
#   input x: (B, T, n_embd)
#
#   1. Run each of the n_heads heads
#      each head: (B, T, n_embd) → (B, T, head_size)
#
#   2. Concatenate all head outputs along the last dimension
#      [h1(x), h2(x), h3(x), h4(x)] → (B, T, n_embd)
#      (head_size × n_heads = (n_embd//n_heads) × n_heads = n_embd)
#
#   3. Projection: a linear transform combines information across heads
#      (B, T, n_embd) → (B, T, n_embd)
# ─────────────────────────────────────────
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Linear transform after concat: merges the head outputs into one representation
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        # Run each head independently, then concatenate the results
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_embd)
        out = self.proj(out)
        return out

# ─────────────────────────────────────────
# Language Model V3: uses MultiHeadAttention
# ─────────────────────────────────────────
class LanguageModelV3(nn.Module):

    def __init__(self):
        super().__init__()
        head_size = n_embd // n_heads   # 64 // 4 = 16
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.sa                 = MultiHeadAttention(n_heads, head_size)  # ← changed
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
# Training
# ─────────────────────────────────────────
model     = LanguageModelV3().to(device)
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
print("Generated text (multi-head attention):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
