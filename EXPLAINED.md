# How the Letter-Guessing Robot Works (Explain Like I'm 5)

English | [한국어](EXPLAINED.ko.md)

This guide explains how the code is built and why it works. Each part starts with a simple story, then shows the real code. The example probabilities and attention figures were measured on the saved models, `model.pt` and `korean_model.pt`.

## 1. The robot has one job

**"What letter comes next?"** That is all it does.

| We show the robot | The robot thinks |
|---|---|
| `First Citize` | `n` 83%, `r` 9%, `s` 3% |
| `KING RICHAR` | `D` 94% |
| `대한민` (the start of "South Korea") | `국` 93% |

To write a story, it repeats the job: guess a letter, stick it on the end, then guess again.

## 2. The whole picture

```
"First Citize"
   │  1. Turn letters into numbers
   ▼
[number, number, number, ...]
   │  2. Add a letter card and a seat card
   ▼
one card of 64 numbers per letter
   │
   │  ┌───────────── Block (4 times) ─────────────┐
   ├─▶│ 3. Even out → 4. Look around → add to card │
   │  │ 5. Even out → 6. Think       → add to card │
   │  └────────────────────────────────────────────┘
   ▼
   │  7. Even out one last time
   │  8. Score all 65 letters
   ▼
"It's n, 83%!"
```

| Step | Name in the code | Job |
|---|---|---|
| 1 | `stoi`, `encode` | Letter → number |
| 2 | `token_embedding`, `position_embedding` | Number → card with meaning and position |
| 3, 5 | `ln1`, `ln2` (LayerNorm) | Keep the numbers a similar size |
| 4 | `MultiHeadAttention` | Look at earlier letters |
| 6 | `FeedForward` | Think about what was found |
| 7 | `ln_f` | Even out one last time |
| 8 | `lm_head` | Score every possible next letter |

## 3. The parts, one by one

### Step 1: Letters become numbers (tokenizer)

The robot can't read letters, only numbers. So every letter in the book gets a number tag.

```
"hello" → [46, 43, 50, 50, 53]
```

```python
chars = sorted(set(text))                      # line up every letter we saw
stoi  = {ch: i for i, ch in enumerate(chars)}  # letter → number
itos  = {i: ch for i, ch in enumerate(chars)}  # number → letter
```

The English book has 65 different characters. The Korean one has 3,305, because each syllable block, such as `가` or `각`, counts as its own character.

The tags are saved with the model. With different tags, the robot would say the wrong letters.

### Step 2: Letter cards and seat cards (embeddings)

The number 46 is only a name tag. So each letter also gets a **card with 64 numbers on it**. They start out random and become useful with practice.

Order matters too: "dog bites man" is not "man bites dog". So we add a **seat card** that says "I'm in seat 3".

```python
x = tok_emb + pos_emb     # letter card + seat card
```

There are only 64 seat cards, so the robot sees **at most 64 letters at once**. That limit is `block_size`. In longer text, it forgets the oldest letters first.

### Step 4: Looking around (attention)

This is the most important part. It's like asking classmates for help. Every letter prepares three things:

| Name | Meaning |
|---|---|
| Query | "Here's what I'm looking for" |
| Key | "Here's what I have" |
| Value | "Here's the information I can give you" |

1. Score how well my query matches each classmate's key.
2. Turn the scores into shares that add up to 100%. This is `softmax`.
3. Mix the classmates' values using those shares.

```python
wei = q @ k.transpose(-2, -1) * head_size**-0.5              # score
wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # hide the future
wei = F.softmax(wei, dim=-1)                                 # shares
return wei @ self.value(x)                                   # mix
```

**Why hide the future?** The test is to guess the next letter, so peeking at the answer would be cheating. A score of `-inf` becomes a share of 0%.

**Why multiply by `head_size**-0.5`?** If scores get too big, one classmate gets nearly all the attention and learning gets harder. This shrinks them.

### Step 4, continued: Four pairs of eyes (multi-head)

One pair of eyes looks in only one way. So we use four and join what they see. Each handles 16 of the 64 numbers.

```python
torch.cat([h(x) for h in self.heads], dim=-1)   # 16 × 4 = 64
```

In the English model, the heads really do look in different places. These are averages measured at the 64th letter:

| Head | Where it mostly looks |
|---|---|
| Layer 1, head 1 | 86% on letters more than 8 back |
| Layer 1, head 2 | 56% on the letter just before |
| Layer 2, head 3 | 84% on the letter just before |

Nobody gave them these jobs. They came out of training.

### Step 6: Thinking alone (feed-forward)

If looking around is gathering ingredients, this is **cooking**. Each letter spreads its information over a bigger table, works on it, then tidies up.

```
64 numbers → spread to 256 → GELU → tidy back to 64
```

`GELU` is a gate that turns some signals down and lets others through. Without a gate like this, two of these layers in a row could do no more than one.

### Steps 3 and 5: Evening out (LayerNorm)

If one friend whispers and another shouts, it's hard to talk. LayerNorm brings everyone to a **similar volume**.

### Adding to the original card (residual connections)

In a game of telephone, the message changes as it travels. So we always pass the original note along too.

```python
x = x + self.sa(self.ln1(x))      # original + what I saw
x = x + self.ffwd(self.ln2(x))    # original + what I thought
```

The `x +` keeps the original information as layers pile up. It also helps the "you got this wrong" signal reach the lower layers.

### Step 8: Keeping score (lm_head)

The robot uses the 64 numbers to score all 65 letters, then turns the scores into probabilities. It **draws** a letter using those odds. It doesn't always pick the favorite, so the writing has variety.

## 4. How the robot learns

1. **Get a question.** Open the book at 32 random places and copy 64 letters from each. The answers are the same text, shifted by one letter.
   ```
   question: H e l l
   answer:   e l l o
   ```
2. **Guess.** The model predicts each next letter.
3. **Grade it.** The less probability it gave the right letter, the bigger the penalty. This is the **loss**.
4. **Find what went wrong.** `loss.backward()` works backwards to see how each number affected the mistake.
5. **Fix it a little.** `optimizer.step()` nudges all the numbers slightly.
6. **Repeat** 5,000 times for English and 7,000 for Korean.

The robot studies 90% of the book. The other 10% stays hidden, and its score on that part is the **val loss**. It shows whether the robot learned or just memorized.

### Reading the scores (lower is better)

| | English | Korean |
|---|---|---|
| Pure guessing | log(65) = 4.17 | log(3305) = 8.10 |
| Text it studied | 1.72 | 2.64 |
| **Text it never saw** | **1.87** | **3.24** |

Korean is like a quiz with 3,305 choices per question, so the two languages' scores can't be compared directly.

Korean also has a wider gap between studied and unseen text (2.64 and 3.24). The robot is partly just used to the book it studied.

## 5. Getting smarter step by step

Every `step` file runs on its own. That means repeated code, but it's easy to compare one step with the next.

| File | New part | What it makes possible | Val loss |
|---|---|---|---|
| `step1_bigram.py` | Letter score table | A start: uses only the previous letter | ~3.3 |
| `step2_attention.py` | Looking around, seat cards | Uses earlier letters | ~2.5 |
| `step3_multihead.py` | Four heads | Looks in several ways | ~2.3 |
| `step4_ffn.py` | Thinking | Makes use of what it gathered | ~2.2 |
| `step5_transformer.py` | Evening out, adding back, 4 layers | Can be stacked deep | ~1.9 |
| `model.py` | Save and load | No need to train again | ~1.9 |

The scores for steps 1 to 5 are the ones recorded in the README when the project was built.

## 6. How big is its brain?

Parameters are the numbers that change during training.

| Part | English | Korean |
|---|---|---|
| Letter cards | 4,160 | 423,040 |
| Seat cards | 4,096 | 8,192 |
| 4 blocks | 199,168 | 791,552 |
| Final LayerNorm | 128 | 256 |
| Letter scores | 4,225 | 426,345 |
| **Total** | **211,777** | **1,649,385** |

About half of the Korean brain is letter cards and letter scores, because there are so many characters. Its cards also hold 128 numbers instead of 64.

## 7. How the files connect

```
download_data.py ─────────▶ data/input.txt  ─┬▶ step1 to step5
                                             └▶ model.py ───────▶ model.pt

download_korean_data.py ──▶ data/korean.txt ──▶ korean_model.py ─┬▶ korean_model.pt
                                                                 └▶ korean_generated.txt
```

- `python model.py` trains, saves and writes some text.
- `from model import ...` does not train, because the training code sits under `if __name__ == "__main__":`.
- Importing still needs the text in `data/`, because the code counts the characters there.
- If the text changes, the number tags can change too, and the model must be retrained.
- `download_korean_data.py` skips an article if at least half of its long paragraphs are already in the data, so the robot doesn't study the same text twice.

## 8. What it can't do

- **It doesn't really understand.** It learned which letters tend to follow which, so it sounds right but makes little sense.
- **Its memory is short.** It can't see back more than 64 letters.
- **It can't chat.** It only continues text. Nobody taught it to answer questions.

Large models such as ChatGPT also work by predicting the next piece of text. They have far bigger brains, read far more, use pieces larger than single letters, and get extra training in conversation.

## 9. Experiments to try

| Change | Question |
|---|---|
| `n_layers = 1` | How much worse is it with fewer layers? |
| `block_size = 128` | Does seeing further back help? |
| Remove `x +` in `Block` | Is it harder to learn without the shortcut? |
| Add dropout | Does the Korean gap between 2.64 and 3.24 shrink? |

Training overwrites `model.pt` or `korean_model.pt`, so change the `checkpoint` name first.
