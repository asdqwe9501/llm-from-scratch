"""
Step 5: LayerNorm + Residual Connections + Block Stacking = Transformer
=========================================================================
Added since Step 4:
  1. Residual connections: x = x + sa(x), x = x + ffwd(x)
  2. LayerNorm (pre-norm): normalize the input of each sublayer
  3. Block class: groups attention + FFN into one unit
  4. Stacking n_layers blocks: learns patterns in layers

[What is a residual connection?]
Stacking many layers can make gradients vanish or explode.
A residual adds the input directly to the output, like a "highway":
  plain:    y = f(x)
  Residual: y = f(x) + x  ← the original x is added directly
  → gradients can flow straight to the deep layers

[What is LayerNorm?]
Normalizes each token vector to mean 0 and standard deviation 1,
which makes training more stable and convergence faster.
Pre-norm (normalize before each sublayer) is the common choice in modern Transformers.

[Why stack blocks?]
Layer 1: simple patterns (relations between neighboring characters)
Layer 2: more complex patterns built on layer 1's output
...Layer n: increasingly abstract patterns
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
n_layers      = 4   # ← added: number of Transformer blocks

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
# Head (same as previous steps)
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
# MultiHeadAttention (same as previous steps)
# ─────────────────────────────────────────
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

# ─────────────────────────────────────────
# FeedForward (same as previous steps)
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
# Block ← new
#
# [Flow]
#   input x: (B, T, n_embd)
#
#   1. Self-Attention + Residual
#      x = x + sa(LayerNorm(x))
#      ↑       ↑
#   original   processed information added
#
#   2. FFN + Residual
#      x = x + ffwd(LayerNorm(x))
#
# Pre-norm: LayerNorm before each sublayer → more stable training
#           (some older implementations normalize afterwards, called post-norm)
# ─────────────────────────────────────────
class Block(nn.Module):

    def __init__(self, n_embd: int, n_heads: int):
        super().__init__()
        head_size  = n_embd // n_heads
        self.sa    = MultiHeadAttention(n_heads, head_size)
        self.ffwd  = FeedForward(n_embd)
        self.ln1   = nn.LayerNorm(n_embd)   # normalize before attention
        self.ln2   = nn.LayerNorm(n_embd)   # normalize before the FFN

    def forward(self, x):
        # Residual + Pre-norm
        x = x + self.sa(self.ln1(x))    # Attention: exchange information between tokens
        x = x + self.ffwd(self.ln2(x))  # FFN: process information at each position
        return x

# ─────────────────────────────────────────
# GPTLanguageModel ← stacks n_layers Blocks
# ─────────────────────────────────────────
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        # Stack n_layers Blocks in order
        self.blocks             = nn.Sequential(*[Block(n_embd, n_heads) for _ in range(n_layers)])
        # Final LayerNorm: normalizes the last block's output
        self.ln_f               = nn.LayerNorm(n_embd)
        self.lm_head            = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T    = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x       = tok_emb + pos_emb
        x       = self.blocks(x)   # pass through n_layers Blocks
        x       = self.ln_f(x)     # final normalization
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
model     = GPTLanguageModel().to(device)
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
print("Generated text (full Transformer):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
print(decode(generated[0].tolist()))
