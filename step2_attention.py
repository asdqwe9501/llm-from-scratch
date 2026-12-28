"""
Step 2: Single-Head Self-Attention + Positional Embedding
==========================================================
Added since Step 1:
  1. token_embedding now has n_embd dimensions (instead of vocab_size)
  2. position_embedding: position information as a learned embedding
  3. Head: scaled dot-product self-attention (single head)
  4. lm_head: final linear layer (n_embd → vocab_size)

[Why do we need attention?]
A bigram model sees only the current character. To predict what follows
"The cat sat on the ___", the model needs the whole preceding context.

Attention lets each token focus on relevant past tokens and gather their information.

[Query / Key / Value]
  Q = "what I'm looking for"
  K = "what I have"
  V = "the actual content"

  score = Q @ K^T / sqrt(head_size)   ← similarity
  weight = softmax(masked_score)       ← block the future, then turn into probabilities
  output = weight @ V                  ← weighted sum

[Causal Mask]
  Training must not see future tokens → set the upper triangle to -inf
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
n_embd        = 64   # embedding size (its own setting, not vocab_size as in Step 1)

# ─────────────────────────────────────────
# Load data and tokenizer (same as Step 1)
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
# [Flow]
#   input x: (B, T, n_embd)
#
#   1. Turn each token into three vectors: Q, K, V
#      Q = x @ W_Q  → "what I'm looking for"
#      K = x @ W_K  → "what I have"
#      V = x @ W_V  → "the actual content"
#
#   2. Compute similarity scores (dot product)
#      wei = Q @ K^T / sqrt(head_size)
#      → (B, T, T): how much token i should look at token j
#
#   3. Causal mask: block future tokens
#      wei[i][j] = -inf  if j > i  (the future is hidden)
#      wei = softmax(wei)           (turn into probabilities)
#
#   4. Weighted sum of V
#      out = wei @ V  → gathers information from relevant past tokens
# ─────────────────────────────────────────
class Head(nn.Module):

    def __init__(self, head_size: int):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # tril: lower-triangular matrix (the mask that hides the future)
        # register_buffer: not a trained parameter, but saved with the model
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Scaled dot-product attention
        # scale: divide by the square root of head_size to keep values from growing too large
        # (if too large, softmax puts nearly all weight on one value and learning gets harder)
        head_size = k.shape[-1]
        wei = q @ k.transpose(-2, -1) * head_size**-0.5  # (B, T, T)

        # Causal mask: positions after the current one become -inf → 0 after softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)  # (B, T, T) — each row sums to 1

        # Weighted sum of values
        v   = self.value(x)   # (B, T, head_size)
        out = wei @ v          # (B, T, head_size)
        return out

# ─────────────────────────────────────────
# Language Model V2: Embedding + Head + lm_head
#
# Changes from Step 1:
#   - token_embedding: vocab_size → n_embd (embedding size is now independent)
#   - position_embedding added: position information as learned vectors
#   - sa_head: Self-Attention Head
#   - lm_head: n_embd → vocab_size (back to vocabulary size)
#
# [Why do we need a position embedding?]
#   Attention knows which tokens are present, but not where they are.
#   "cat sat" and "sat cat" use the same words but mean different things.
#   Adding a position embedding lets the model learn order.
# ─────────────────────────────────────────
class LanguageModelV2(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)  # ← added
        self.sa_head            = Head(n_embd)                       # ← added
        self.lm_head            = nn.Linear(n_embd, vocab_size)     # ← added

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Add token embedding and position embedding
        tok_emb = self.token_embedding(idx)                              # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=device))  # (T, n_embd)
        x       = tok_emb + pos_emb  # (B, T, n_embd) — added by broadcasting

        # Self-Attention
        x = self.sa_head(x)   # (B, T, n_embd)

        # Final classification: n_embd → vocab_size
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
            # Drop the oldest tokens beyond block_size (stays within the position embedding range)
            idx_cond   = idx[:, -block_size:]
            logits, _  = self(idx_cond)
            logits     = logits[:, -1, :]
            probs      = F.softmax(logits, dim=-1)
            idx_next   = torch.multinomial(probs, num_samples=1)
            idx        = torch.cat([idx, idx_next], dim=1)
        return idx

# ─────────────────────────────────────────
# Training
# ─────────────────────────────────────────
model     = LanguageModelV2().to(device)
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
print("Generated text (single-head attention):")
print("="*50)
context   = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
