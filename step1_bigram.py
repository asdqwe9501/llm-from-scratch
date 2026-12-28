"""
Step 1: Bigram Language Model
=============================
The simplest language model: predict the next character from the current one alone.

What you learn in this file:
- Character-level tokenizer (characters -> numbers)
- Embedding table (a "next character scoreboard" for each character)
- Cross-entropy loss (how wrong the predictions are)
- Training loop (AdamW optimizer)
- Text generation (random sampling)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)

# ─────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────
batch_size   = 32   # sequences per training step
block_size   = 64   # maximum sequence length (context window)
max_iters    = 5000 # total training steps
eval_interval = 500 # print the loss every this many steps
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters   = 200  # batches used to estimate the loss

# ─────────────────────────────────────────
# Load data
# ─────────────────────────────────────────
with open('data/input.txt', 'r') as f:
    text = f.read()

# ─────────────────────────────────────────
# Tokenizer: characters <-> numbers
#
# [Concept]
# A computer can't process characters directly, so we turn them into numbers.
# Collect the unique characters in the text to build a vocabulary,
# then give each character a number.
#
# Example:
#   vocab = ['a', 'b', 'c', ...]
#   stoi  = {'a': 0, 'b': 1, 'c': 2, ...}
#   itos  = {0: 'a', 1: 'b', 2: 'c', ...}
#   encode("hello") → [number of h, of e, of l, of l, of o]
#   decode([...])   → "hello"
# ─────────────────────────────────────────
chars     = sorted(set(text))          # unique characters in the text
vocab_size = len(chars)                # Shakespeare text: 65
stoi      = {ch: i for i, ch in enumerate(chars)}  # character → number
itos      = {i: ch for i, ch in enumerate(chars)}  # number → character

def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]

def decode(l: list[int]) -> str:
    return ''.join(itos[i] for i in l)

print(f"vocab size: {vocab_size}")
print(f"encode example: {encode('Hello')}")
print(f"decode example: {decode(encode('Hello'))}")

# ─────────────────────────────────────────
# Data split and batching
#
# [Concept]
# Split the text into train (90%) and val (10%).
# get_batch() picks sequences of length block_size at random positions.
#
# Example (block_size=4):
#   text: "Hello World"
#   x = "Hell"  → model input
#   y = "ello"  → targets (x shifted by one character)
#
#   So at each position the model must predict the next character:
#   'H' → 'e', 'e' → 'l', 'l' → 'l', 'l' → 'o'
# ─────────────────────────────────────────
data  = torch.tensor(encode(text), dtype=torch.long)
n     = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

def get_batch(split: str):
    d   = train_data if split == 'train' else val_data
    ix  = torch.randint(len(d) - block_size, (batch_size,))  # random start positions
    x   = torch.stack([d[i:i+block_size]   for i in ix])    # (B, T) inputs
    y   = torch.stack([d[i+1:i+block_size+1] for i in ix])  # (B, T) targets
    return x.to(device), y.to(device)

# ─────────────────────────────────────────
# Loss estimate (for monitoring only, not used in training)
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
# [Concept]
# The embedding table is a vocab_size × vocab_size matrix.
# Each row holds the scores (logits) for every next character, given the current one.
#
# Example:
#   token_embedding_table[5] = [0.1, -0.3, 2.1, ...]
#   → scores for each possible next character when the current one is number 5
#   → softmax turns them into probabilities, and we sample from those
#
# forward():
#   input idx (B, T) → look up logits at each position → compute loss
#
# generate():
#   start from one character and generate max_new_tokens more, one at a time
# ─────────────────────────────────────────
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size: int):
        super().__init__()
        # vocab_size × vocab_size embedding table
        # row = current character, column = next-character score (logit)
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) — token number at each position
        # logits: (B, T, vocab_size) — next-token scores at each position
        logits = self.token_embedding_table(idx)

        if targets is None:
            return logits, None

        # Compute the cross-entropy loss
        # Reshape (B, T, C) → (B*T, C), the layout used for F.cross_entropy
        B, T, C = logits.shape
        logits_flat  = logits.view(B*T, C)
        targets_flat = targets.view(B*T)
        loss = F.cross_entropy(logits_flat, targets_flat)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        # idx: (B, T) — the character sequence so far
        for _ in range(max_new_tokens):
            # Looking only at the last character is what makes this a bigram model
            logits, _ = self(idx[:, -1:])      # (B, 1, vocab_size)
            logits     = logits[:, -1, :]       # (B, vocab_size)
            probs      = F.softmax(logits, dim=-1)
            idx_next   = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx        = torch.cat([idx, idx_next], dim=1)         # (B, T+1)
        return idx

# ─────────────────────────────────────────
# Training
# ─────────────────────────────────────────
model     = BigramLanguageModel(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"\nTraining started (device: {device})")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

for step in range(max_iters):

    # Print train/val loss at regular intervals
    if step % eval_interval == 0:
        losses = estimate_loss(model)
        print(f"step {step:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Train on one batch
    xb, yb  = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# ─────────────────────────────────────────
# Text generation
# ─────────────────────────────────────────
print("\n" + "="*50)
print("Generated text (bigram model):")
print("="*50)
context = torch.zeros((1, 1), dtype=torch.long, device=device)  # start from '\n'
generated = model.generate(context, max_new_tokens=400)
print(decode(generated[0].tolist()))
