# LLM From Scratch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bigram 언어 모델에서 시작해 단계별로 Transformer를 완성하고, 각 단계마다 개념을 설명하며 구현한다.

**Architecture:** 각 step 파일은 완전 독립 실행 가능. Tokenizer + 모델 정의 + 학습 루프 + 생성이 한 파일에 포함. 단계마다 이전 단계에서 추가된 컴포넌트를 명시한다.

**Tech Stack:** Python 3.10+, PyTorch (autograd만 사용, 고수준 블록 직접 구현)

**Spec:** `C:\Users\asdqw\OneDrive\Desktop\llm-from-scratch\design.md`

## Global Constraints

- `nn.MultiheadAttention`, `nn.TransformerEncoder` 등 고수준 블록 사용 금지
- 각 step 파일은 단독 실행 가능 (`python stepN.py`)
- CPU에서 5분 이내 학습 가능한 하이퍼파라미터 유지
- block_size=64, batch_size=32, n_embd=64, n_heads=4, n_layers=4, lr=3e-4, max_iters=5000
- 활성화 함수: GELU
- Positional encoding: Learned embedding

## Review Focus

- Attention mask: 미래 토큰을 보지 않는 causal mask가 올바르게 적용되는지 (상삼각 마스크)
- Positional embedding 범위: 입력 길이가 block_size를 초과할 때 index out of range 발생 가능
- Multi-head split: n_embd가 n_heads로 나누어 떨어지지 않을 때 오류
- LayerNorm 위치: Pre-norm vs Post-norm — 잘못된 위치는 학습 불안정으로 이어짐
- 생성 시 context 잘라내기: block_size 초과 시 오래된 토큰 제거 필요

---

## Task 0: 환경 설정 및 데이터 준비

**Files:**
- Create: `data/input.txt` (tinyshakespeare 다운로드)
- Create: `requirements.txt`

**Interfaces:**
- Produces: `data/input.txt` — 모든 step 파일이 이 경로에서 텍스트 로드

- [ ] **Step 1: requirements.txt 작성**

```
torch
```

- [ ] **Step 2: tinyshakespeare 다운로드**

```python
import urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "data/input.txt")
```

- [ ] **Step 3: 데이터 확인**

Run: `python -c "text=open('data/input.txt').read(); print(len(text), 'chars'); print(text[:200])"`
Expected: 약 1,115,394 chars, Shakespeare 텍스트 첫 200자 출력

---

## Task 1: step1_bigram.py — 가장 단순한 언어 모델

**Files:**
- Create: `step1_bigram.py`

**개념 (구현 전 설명):**
- 언어 모델이란: "다음 단어가 뭘지 예측하는 기계"
- Character-level tokenizer: 텍스트를 문자 단위로 숫자로 변환
- Bigram: 현재 문자 하나만 보고 다음 문자를 예측 (가장 단순)
- 임베딩 테이블: vocab_size × vocab_size 행렬, 각 행 = 다음 문자의 확률 분포 (logits)
- Cross-entropy loss: 예측이 틀릴수록 높아지는 손실 함수

**Interfaces:**
- Produces: 학습 루프 패턴, tokenizer 패턴 — step2~5가 동일 구조 재사용

- [ ] **Step 1: Tokenizer 구현 (파일 상단)**

`encode(s: str) -> list[int]`, `decode(l: list[int]) -> str`
vocab = 텍스트에 등장하는 고유 문자들, stoi/itos dict로 구현

- [ ] **Step 2: 데이터 분할 및 배치 함수**

`get_batch(split: str) -> tuple[Tensor, Tensor]`
train 90% / val 10% 분할, block_size 길이 시퀀스 batch_size개 랜덤 샘플
x = 입력 (B, T), y = x를 한 칸 오른쪽으로 민 타겟 (B, T)

- [ ] **Step 3: BigramLanguageModel 클래스 구현**

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int): ...
    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]: ...
    def generate(self, idx: Tensor, max_new_tokens: int) -> Tensor: ...
```
- `self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)`
- forward: logits = embedding(idx), loss = F.cross_entropy(logits, targets)
- generate: 루프로 forward → softmax → multinomial sampling → append

- [ ] **Step 4: 학습 루프 작성**

AdamW optimizer, max_iters=5000, eval_interval=500마다 train/val loss 출력

- [ ] **Step 5: 실행 및 결과 확인**

Run: `python step1_bigram.py`
Expected: loss가 약 4.2에서 시작해 2.5 이하로 감소, 마지막에 셰익스피어풍 텍스트 생성

---

## Task 2: step2_attention.py — Self-Attention + Positional Embedding

**Files:**
- Create: `step2_attention.py`

**개념 (구현 전 설명):**
- Bigram의 한계: 현재 문자 하나만 봄 → 앞 문맥을 모름
- Attention의 직관: "관련 있는 과거 단어들에 집중해서 정보를 모은다"
- Query/Key/Value: Q=내가 찾는 것, K=내가 가진 것, V=실제 내용
- Scaled dot-product: score = QKᵀ / √d_k → softmax → V 가중합
- Causal mask: 미래는 볼 수 없음 (상삼각 행렬을 -inf로)
- Positional embedding: 위치 정보를 학습 가능한 임베딩으로 추가

**Interfaces:**
- Consumes: Tokenizer, get_batch, 학습 루프 패턴 (Task 1과 동일)
- Produces: `Head` class — Task 3이 이를 n개 조합

- [ ] **Step 1: Head 클래스 구현**

```python
class Head(nn.Module):
    def __init__(self, head_size: int): ...
    def forward(self, x: Tensor) -> Tensor: ...
```
- `self.key = nn.Linear(n_embd, head_size, bias=False)`
- `self.query = nn.Linear(n_embd, head_size, bias=False)`
- `self.value = nn.Linear(n_embd, head_size, bias=False)`
- `self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))`
- forward: wei = Q@Kᵀ / head_size**0.5 → mask(-inf) → softmax → @V

- [ ] **Step 2: LanguageModel 수정 — 임베딩 + Head 추가**

```python
class LanguageModelV2(nn.Module):
    def __init__(self, vocab_size: int): ...
```
- `self.token_embedding = nn.Embedding(vocab_size, n_embd)`
- `self.position_embedding = nn.Embedding(block_size, n_embd)`  ← 추가
- `self.sa_head = Head(n_embd)`  ← 추가
- `self.lm_head = nn.Linear(n_embd, vocab_size)`
- forward: tok_emb + pos_emb → Head → lm_head

- [ ] **Step 3: 실행 및 비교**

Run: `python step2_attention.py`
Expected: val loss가 step1보다 낮음 (약 2.3 이하)

---

## Task 3: step3_multihead.py — Multi-Head Attention

**Files:**
- Create: `step3_multihead.py`

**개념 (구현 전 설명):**
- 단일 head의 한계: 한 가지 관점으로만 집중
- Multi-head: 여러 head가 각자 다른 관점으로 집중 → 결과를 concat
- 예시: head1=주어-동사 관계, head2=시제, head3=감정 등

**Interfaces:**
- Consumes: `Head` (Task 2와 동일 구현 복사)
- Produces: `MultiHeadAttention` class — Task 4가 이를 사용

- [ ] **Step 1: MultiHeadAttention 클래스 구현**

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, head_size: int): ...
    def forward(self, x: Tensor) -> Tensor: ...
```
- `self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])`
- `self.proj = nn.Linear(n_embd, n_embd)`
- forward: torch.cat([h(x) for h in self.heads], dim=-1) → proj

- [ ] **Step 2: 모델에 MultiHeadAttention 적용**

head_size = n_embd // n_heads = 16, num_heads = 4

- [ ] **Step 3: 실행 및 비교**

Run: `python step3_multihead.py`
Expected: val loss가 step2보다 낮음

---

## Task 4: step4_ffn.py — Feed-Forward Network

**Files:**
- Create: `step4_ffn.py`

**개념 (구현 전 설명):**
- Attention만의 한계: 토큰 간 정보를 모았지만 "생각"하지 않음
- FFN 역할: 각 토큰 위치에서 독립적으로 비선형 변환 → 패턴을 기억
- 구조: Linear(n_embd → 4*n_embd) → GELU → Linear(4*n_embd → n_embd)
- 4× 확장: 더 넓은 공간에서 비선형 표현 → 다시 압축

**Interfaces:**
- Consumes: `MultiHeadAttention` (Task 3)
- Produces: `FeedForward` class — Task 5가 Block에 포함

- [ ] **Step 1: FeedForward 클래스 구현**

```python
class FeedForward(nn.Module):
    def __init__(self, n_embd: int): ...
    def forward(self, x: Tensor) -> Tensor: ...
```
- `nn.Sequential(Linear(n_embd, 4*n_embd), nn.GELU(), Linear(4*n_embd, n_embd))`

- [ ] **Step 2: 모델에 FeedForward 추가**

MultiHeadAttention → FeedForward 순서로 연결

- [ ] **Step 3: 실행 및 비교**

Run: `python step4_ffn.py`
Expected: val loss 추가 감소

---

## Task 5: step5_transformer.py — LayerNorm + Residual + 블록 스태킹

**Files:**
- Create: `step5_transformer.py`

**개념 (구현 전 설명):**
- 왜 깊게 쌓는가: 단순 패턴 → 복잡한 패턴을 계층적으로 학습
- Residual connection: x + f(x) — gradient가 직접 흐르는 "고속도로"
- LayerNorm (Pre-norm): 각 블록 입력을 정규화 → 학습 안정화
- Block = MultiHeadAttention + FFN, 각각 residual 적용

**Interfaces:**
- Consumes: `MultiHeadAttention`, `FeedForward` (Task 3, 4)
- Produces: `Block`, `GPTLanguageModel` — model.py가 이를 기반으로 함

- [ ] **Step 1: Block 클래스 구현**

```python
class Block(nn.Module):
    def __init__(self, n_embd: int, n_heads: int): ...
    def forward(self, x: Tensor) -> Tensor: ...
```
- `self.sa = MultiHeadAttention(n_heads, n_embd // n_heads)`
- `self.ffwd = FeedForward(n_embd)`
- `self.ln1 = nn.LayerNorm(n_embd)`
- `self.ln2 = nn.LayerNorm(n_embd)`
- forward: `x = x + self.sa(self.ln1(x))` → `x = x + self.ffwd(self.ln2(x))`

- [ ] **Step 2: GPTLanguageModel 완성**

`nn.Sequential(*[Block(...) for _ in range(n_layers)])` + 최종 LayerNorm

- [ ] **Step 3: 실행 및 최종 비교**

Run: `python step5_transformer.py`
Expected: val loss 1.9 이하, 생성 텍스트가 step1보다 훨씬 그럴듯함

---

## Task 6: model.py — 완성 모델 (save/load 포함)

**Files:**
- Create: `model.py`

**Interfaces:**
- Consumes: step5의 모든 컴포넌트 (클린 통합)
- Produces: 저장 가능한 완성 모델

- [ ] **Step 1: step5 클린 리팩토링**

모든 클래스를 한 파일에 정리, 하이퍼파라미터를 상단 config로 분리

- [ ] **Step 2: 체크포인트 저장/로드 추가**

학습 완료 후 `torch.save(model.state_dict(), 'model.pt')`
로드: `model.load_state_dict(torch.load('model.pt'))`

- [ ] **Step 3: 텍스트 생성 예시**

저장된 모델 로드 후 500 토큰 생성 출력

- [ ] **Step 4: 최종 실행**

Run: `python model.py`
Expected: 학습 → 저장 → 로드 → 생성 전체 파이프라인 동작
