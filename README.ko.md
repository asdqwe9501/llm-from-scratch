# LLM From Scratch — 바닥부터 만드는 언어 모델

[English](README.md) | 한국어

파이썬 + PyTorch로 Bigram에서 Transformer까지 단계별로 구현합니다.
각 단계는 독립적으로 실행 가능하며, 컴포넌트 하나씩 추가하면서 원리를 체감합니다.

구조와 원리를 5살 눈높이로 자세히 풀어 쓴 설명은 [EXPLAINED.ko.md](EXPLAINED.ko.md)에 있습니다.

---

## 빠른 시작

```bash
pip install torch
python download_data.py   # 데이터 다운로드 (tinyshakespeare)
python step1_bigram.py    # Step 1부터 순서대로 실행
```

---

## 핵심 개념 (5살 버전)

### 언어 모델이란?

> 친구가 "나는 밥을 ___" 이라고 말하다 멈췄을 때,
> 당신은 "먹었다"가 올 것 같다고 느끼죠?
> 그게 언어 모델입니다. **다음에 올 문자(단어)를 예측하는 기계**입니다.

### Character-level Tokenizer

텍스트를 컴퓨터가 처리하려면 숫자가 필요합니다.

```
'h' → 0,  'e' → 1,  'l' → 2,  'o' → 3  ...
"hello" → [0, 1, 2, 2, 3]
```

셰익스피어 텍스트에는 약 65개의 고유 문자가 등장합니다.

### Cross-entropy Loss

예측이 얼마나 틀렸는지 나타내는 숫자입니다.

- 완벽하게 맞추면 → 0에 가까움
- 완전히 무작위로 찍으면 → `log(65) ≈ 4.17`
- 학습할수록 이 숫자가 낮아집니다

---

## 단계별 구현

### Step 1: Bigram (`step1_bigram.py`) — val loss ~3.3

**아이디어:** 현재 문자 **하나**만 보고 다음 문자를 예측.

> `'h'`를 봤다 → 다음은 아마 `'e'`일 것이다
> `'q'`를 봤다 → 다음은 아마 `'u'`일 것이다

**구조:**
```
임베딩 테이블 (65 × 65)
  ↑ 행 = 현재 문자
  ↑ 열 = 다음 문자가 될 점수 (logits)
→ softmax → 확률 분포 → 샘플링
```

**한계:** 앞 문맥을 완전히 무시합니다.
"The cat sat on the ___" → `'e'` 하나만 보고 예측.

---

### Step 2: Self-Attention (`step2_attention.py`) — val loss ~2.5

**아이디어:** 과거 토큰들 중 **관련 있는 것에 집중**해서 정보를 모은다.

> "나는 **은행**에 갔다. 거기서 **돈**을 찾았다."
> → `돈` 위치에서 `은행`에 높은 attention을 줌

**Query / Key / Value:**
```
Q (Query)  = "내가 찾고 있는 것" (질문)
K (Key)    = "내가 가진 것의 태그" (목차)
V (Value)  = "실제 정보 내용"

score = Q · K^T / √head_size   → 얼마나 관련 있는가?
weight = softmax(score)         → 확률로 변환
output = weight × V             → 관련 있는 것들을 가중합
```

**Causal Mask (인과 마스크):**
훈련할 때 모델이 미래 단어를 미리 보면 아무 의미가 없습니다.
→ 미래 위치를 `-inf`로 채워서 차단합니다.

```
위치: 0  1  2  3
  0: [O  X  X  X]   ← 0번 위치는 자기 자신만 볼 수 있음
  1: [O  O  X  X]
  2: [O  O  O  X]
  3: [O  O  O  O]
```

**Positional Embedding:**
Attention은 "어떤 토큰"인지만 보고 "어디에 있는지"는 모릅니다.
위치 임베딩을 더해줌으로써 모델이 순서를 학습합니다.

```
최종 입력 = 토큰 임베딩 + 위치 임베딩
```

---

### Step 3: Multi-Head Attention (`step3_multihead.py`) — val loss ~2.3

**아이디어:** 단일 Head는 한 가지 관점만 가집니다. Head를 여러 개 쓰면 여러 관점을 동시에 학습합니다.

```
Head 1 → 주어-동사 관계 집중
Head 2 → 시제 관련 단어 집중
Head 3 → 감정/톤 관련 단어 집중
Head 4 → 근접한 위치 단어 집중
```

**차원 계산:**
```
n_embd = 64,  n_heads = 4
→ head_size = 64 / 4 = 16  (각 Head가 담당하는 차원)
→ 4개 Head 출력을 이어 붙임: 16 × 4 = 64  (원래 크기 유지)
```

---

### Step 4: Feed-Forward Network (`step4_ffn.py`) — val loss ~2.2

**아이디어:**
- Attention = **정보 수집** ("관련 있는 것 모아라")
- FFN = **정보 처리** ("모은 정보로 뭔가 판단해라")

FFN은 각 토큰 위치에서 **독립적으로** 작동합니다.

**구조:**
```
Linear(64 → 256) → GELU → Linear(256 → 64)
         ↑                         ↑
   넓은 공간으로 확장         원래 크기로 압축
   (복잡한 패턴 표현 가능)
```

**GELU vs ReLU:**
```
ReLU(x) = max(0, x)   → 단순, 음수는 무조건 0
GELU(x) = x · Φ(x)   → 부드러운 비선형, GPT-2에서 사용
```

---

### Step 5: Transformer 완성 (`step5_transformer.py`) — val loss ~1.9

두 가지 핵심 기술을 추가해서 블록을 깊게 쌓을 수 있게 됩니다.

**Residual Connection (잔차 연결):**

> 여러 층을 쌓으면 "앞 층의 정보가 뒤로 갈수록 사라지는" 문제가 생깁니다.
> Residual은 **고속도로**를 만들어줍니다.

```
일반:    y = f(x)
Residual: y = f(x) + x   ← 원본 x가 직접 더해짐

덕분에 gradient가 깊은 층까지 직접 흐릅니다.
```

**LayerNorm:**

> 각 층에서 값들이 너무 크거나 작아지면 학습이 불안정해집니다.
> LayerNorm은 각 토큰 벡터를 "평균 0, 표준편차 1"로 정규화합니다.

**Pre-norm (우리가 쓰는 방식):**
```python
x = x + Attention(LayerNorm(x))   # Attention 전에 정규화
x = x + FFN(LayerNorm(x))         # FFN 전에 정규화
```

**블록 스태킹:**
```
1층: 간단한 패턴 (인접 문자 관계)
2층: 1층 출력을 입력으로 더 복잡한 패턴
3층: 더 추상적인 패턴
4층: 더 고수준의 의미 패턴
```

---

## 단계별 성능 비교

| 파일 | 추가 컴포넌트 | val loss | 생성 품질 |
|---|---|---|---|
| step1_bigram.py | 임베딩 테이블만 | ~3.3 | 무작위 문자 나열 |
| step2_attention.py | Single-head attention + 위치 임베딩 | ~2.5 | 단어처럼 보이기 시작 |
| step3_multihead.py | Multi-head attention | ~2.3 | 단어 패턴 개선 |
| step4_ffn.py | Feed-Forward Network | ~2.2 | 대사 형식 등장 |
| step5_transformer.py | LayerNorm + Residual + 4 Blocks | ~1.9 | 셰익스피어 문체 모방 |
| model.py | 완성 모델 (save/load) | ~1.9 | 동일 |

---

## 최종 모델 사용법

```python
# 학습 + 저장
python model.py

# 저장된 모델로 텍스트 생성 (python 대화형)
import torch
from model import GPTLanguageModel, block_size, device

ckpt  = torch.load('model.pt', weights_only=False)
stoi  = ckpt['stoi']
itos  = ckpt['itos']
decode = lambda l: ''.join(itos[i] for i in l)

model = GPTLanguageModel().to(device)
model.load_state_dict(ckpt['state_dict'])
model.eval()

context   = torch.zeros((1,1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
print(decode(generated[0].tolist()))
```

---

## 파일 구조

```
llm-from-scratch/
├── data/
│   └── input.txt           # tinyshakespeare (~1MB)
├── step1_bigram.py         # Bigram model
├── step2_attention.py      # + Single-head attention + positional embedding
├── step3_multihead.py      # + Multi-head attention
├── step4_ffn.py            # + Feed-Forward Network (GELU)
├── step5_transformer.py    # + LayerNorm + Residual + 블록 스태킹
├── model.py                # 완성 GPT-like model (save/load 포함)
├── download_data.py        # tinyshakespeare 다운로드
├── download_korean_data.py # 한국어 위키피디아 수집
├── korean_model.py         # 한국어 GPT 모델 (n_embd=128)
├── requirements.txt        # torch
├── EXPLAINED.ko.md         # 구조와 원리 상세 설명 (5살 버전)
└── design.md               # 설계 문서
```

---

## 한국어 실험 결과

```bash
python download_korean_data.py   # 한국어 위키피디아 알찬 글 수집
python korean_model.py           # 한국어 모델 학습 + 생성
```

| 항목 | 영어 (셰익스피어) | 한국어 (위키피디아) |
|---|---|---|
| 데이터 | 1,115,394자 | 1,480,014자 |
| vocab | 65자 | 3,305자 |
| n_embd | 64 | 128 |
| 파라미터 수 | 211,777 | 1,649,385 |
| 학습 횟수 | 5,000 | 7,000 |
| 초기 loss | ~4.3 | ~8.3 (log(3305)=8.10) |
| 최종 val loss | ~1.9 | ~3.24 |

한국어는 vocab이 약 50배 크기 때문에 초기 loss가 높습니다 (무작위 예측 = log(vocab_size)).
vocab 크기가 다르므로 영어와 한국어의 loss를 직접 비교할 수는 없습니다.
생성 텍스트에는 한글 단어와 조사 패턴이 나타나지만, 문장의 뜻은 아직 통하지 않습니다.

---

## 더 공부하려면

- 하이퍼파라미터를 바꿔보세요: `n_embd`, `n_heads`, `n_layers`, `block_size`
- Dropout을 직접 추가해보세요 (`Head.forward`의 `wei` 뒤, `FeedForward.net` 마지막 Linear 뒤)
- `block_size`를 늘려서 더 긴 문맥을 학습시켜보세요
- 한국어 데이터를 더 모아서 (5000 iter 더) 결과가 개선되는지 확인해보세요
