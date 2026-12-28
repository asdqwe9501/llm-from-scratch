# LLM From Scratch

English | [한국어](README.ko.md)

A small GPT-style language model built step by step in Python and PyTorch, from a bigram model to a full Transformer. Each step adds one component and runs on its own, so you can see what each part contributes.

For a detailed, beginner-friendly tour of the architecture, read [EXPLAINED.md](EXPLAINED.md).

> The design notes in `design.md` and `docs/` are in Korean.

## Quick start

```bash
pip install torch
python download_data.py   # download tinyshakespeare
python step1_bigram.py    # then run the steps in order
```

The scripts use a GPU if PyTorch finds one, and the CPU otherwise.

## The steps

| File | What it adds | Val loss |
|---|---|---|
| `step1_bigram.py` | Embedding table only; sees one character | ~3.3 |
| `step2_attention.py` | Single-head self-attention, positional embedding | ~2.5 |
| `step3_multihead.py` | Multi-head attention (4 heads) | ~2.3 |
| `step4_ffn.py` | Feed-forward network with GELU | ~2.2 |
| `step5_transformer.py` | LayerNorm, residual connections, 4 stacked blocks | ~1.9 |
| `model.py` | Same model, with checkpoint save and load | ~1.9 |

Loss measures how wrong the predictions are, so lower is better. Random guessing over 65 characters gives `log(65) ≈ 4.17`.

## Architecture

```
characters → token embedding + positional embedding
           → 4 × [LayerNorm → multi-head attention → + residual
                  LayerNorm → feed-forward        → + residual]
           → LayerNorm → linear → next-character probabilities
```

| Setting | English | Korean |
|---|---|---|
| Context length (`block_size`) | 64 | 64 |
| Embedding size (`n_embd`) | 64 | 128 |
| Heads / layers | 4 / 4 | 4 / 4 |
| Batch size | 32 | 32 |
| Learning rate (AdamW) | 3e-4 | 3e-4 |

Attention, multi-head attention and the Transformer block are written by hand, without `nn.MultiheadAttention` or `nn.TransformerEncoder`.

## Korean experiment

The same architecture, trained on Korean Wikipedia articles at the syllable level.

```bash
python korean_model.py            # train and generate; data is included
python download_korean_data.py    # optional: collect more articles
```

| | English (Shakespeare) | Korean (Wikipedia) |
|---|---|---|
| Characters of data | 1,115,394 | 1,480,014 |
| Vocabulary | 65 | 3,305 |
| Parameters | 211,777 | 1,649,385 |
| Training iterations | 5,000 | 7,000 |
| Random-guess loss | 4.17 | 8.10 |
| Final val loss | ~1.9 | ~3.24 |

The two losses are not directly comparable because the vocabularies differ in size. The Korean model picks up real words and particles, but its sentences do not make sense yet.

## Generate text from a saved model

`python model.py` trains the model and saves `model.pt`. Importing it does not start training:

```python
import torch
from model import GPTLanguageModel, device

ckpt = torch.load('model.pt', map_location=device, weights_only=True)
model = GPTLanguageModel().to(device)
model.load_state_dict(ckpt['state_dict'])
model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
tokens = model.generate(context, max_new_tokens=500)[0].tolist()
print(''.join(ckpt['itos'][i] for i in tokens))
```

`data/input.txt` must be present, since the vocabulary size is computed from it.

## Files

| Path | Contents |
|---|---|
| `step1_bigram.py` … `step5_transformer.py` | One standalone script per step |
| `model.py`, `model.pt` | Final English model and its weights |
| `korean_model.py`, `korean_model.pt` | Korean model and its weights |
| `korean_generated.txt` | Sample output from the Korean model |
| `download_data.py`, `download_korean_data.py` | Data download scripts |
| `data/` | Training text |
| `design.md`, `docs/` | Design notes and build plan (Korean) |

## Things to try

- Change `n_embd`, `n_heads`, `n_layers` or `block_size`.
- Add dropout after the attention weights and after the last feed-forward layer.
- Collect more Korean text and see whether the val loss drops.

## Data sources

- `data/input.txt`: tinyshakespeare, from [karpathy/char-rnn](https://github.com/karpathy/char-rnn).
- `data/korean.txt`: article text from [Korean Wikipedia](https://ko.wikipedia.org), by its contributors, available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Headings and short parentheticals were partly stripped.
