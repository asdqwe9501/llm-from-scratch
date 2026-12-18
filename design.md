# LLM From Scratch — 설계 문서

**날짜:** 2026-12-18

## 목적 (Intent & Why)

파이썬과 PyTorch로 Transformer 기반 Language Model을 단계별로 직접 구현해
LLM의 작동 원리를 코드로 체감한다. "왜 이 컴포넌트가 필요한가"를 각 단계에서
직접 확인하는 것이 목표다.

## Goals

- Bigram → Self-Attention → Multi-Head → FFN → LayerNorm → Residual 순서로
  컴포넌트를 하나씩 추가하면서 각각의 역할을 이해
- 학습과 텍스트 생성까지 실제로 돌아가는 코드 완성
- 각 단계가 이전 단계와 어떻게 다른지 코드에서 직접 비교 가능

## Non-Goals

- 대규모 모델 학습 (GPU 클러스터, 분산 학습)
- BPE/SentencePiece 토크나이저 — 교육 목적으로 character-level만 구현
- 프로덕션용 inference 최적화 (quantization, flash attention 등)

## Anti-Goals

- 고수준 HuggingFace/Keras API 사용 → 원리 이해를 방해
- 성능보다 명확성 우선 — 느려도 읽기 쉬운 코드

## 제약 조건

- Python 3.10+, PyTorch (autograd 활용, `nn.MultiheadAttention` 등 고수준 블록 미사용)
- CPU에서도 수 분 내에 학습 가능한 소규모 하이퍼파라미터
- 외부 ML 라이브러리 미사용 (numpy, torch만)

## 선택한 접근법 (B+C)

PyTorch tensor + autograd 위에서, Bigram부터 단계별로 Transformer를 완성한다.

검토한 대안:
- **순수 NumPy**: 역전파 수학에서 막혀 본질(구조)보다 수학에 시간 소비 위험
- **처음부터 완성 Transformer**: "왜 이게 필요한지" 체감하기 어려움

## 데이터

- `tinyshakespeare` (약 1MB 영문 텍스트) — 짧고, 튜토리얼 표준, 결과 확인 쉬움
- Character-level tokenizer 직접 구현 (vocab 크기 ~65)

## 파일 구조

```
llm-from-scratch/
├── data/
│   └── input.txt           # tinyshakespeare 다운로드 후 저장
├── step1_bigram.py         # Bigram model — 가장 단순한 LM
├── step2_attention.py      # + Single-head self-attention
├── step3_multihead.py      # + Multi-head attention
├── step4_ffn.py            # + Feed-Forward Network
├── step5_transformer.py    # + LayerNorm + Residual + 블록 스태킹
└── model.py                # 완성된 GPT-like model (전체 통합)
```

각 step 파일은 이전 단계에서 무엇이 추가/변경됐는지 상단에 주석으로 명시.

## 하이퍼파라미터 (CPU용 소규모)

| 파라미터 | 값 |
|---|---|
| block_size (context 길이) | 64 |
| batch_size | 32 |
| n_embd (임베딩 차원) | 64 |
| n_heads | 4 |
| n_layers | 4 |
| learning_rate | 3e-4 |
| max_iters | 5000 |
| eval_interval | 500 |

## 각 단계 요약

| 파일 | 추가되는 컴포넌트 | 핵심 질문 |
|---|---|---|
| step1 | Embedding table, 학습 루프 | LM이란 무엇인가? |
| step2 | Scaled dot-product attention (1 head) | Attention이 왜 필요한가? |
| step3 | Multi-head + head split/concat | 왜 head를 나누는가? |
| step4 | FFN (Linear → ReLU → Linear) | Attention만으로 부족한 이유? |
| step5 | LayerNorm, Residual, 블록 스태킹 | 왜 깊게 쌓을 수 있는가? |

## 추가 결정 사항 (빌더 검토 반영)

- **step 파일 구조**: 각 파일 완전 독립 실행 가능 (import 없이 `python stepN.py`로 실행)
- **활성화 함수**: GELU 사용 (ReLU 대신 — 실제 GPT와 동일)
- **Positional Encoding**: Learned embedding 방식, step2에서 attention과 함께 도입
- **체크포인트**: `model.py`에만 torch.save/load 추가
- **model.py 범위**: step5 클린 리팩토링 (새 기능 없음)

## 교육 방식

각 단계를 구현하기 전에:
1. **개념 설명** — 왜 이게 필요한지, 비유/직관으로 설명
2. **간단한 예시** — 핵심 아이디어를 최소한의 코드로 먼저 보여줌
3. **실제 구현** — 예시를 확장해 step 파일 완성, 각 줄 설명
4. **확인** — 실행해서 loss 변화 등 결과 확인

## 빌더에게 남기는 것

- 각 step 파일 상단에 이전 단계 대비 변경점 명시
- 학습 시 매 eval_interval마다 train/val loss 출력
- 최종 `model.py`에서 텍스트 생성 예시 포함
- tinyshakespeare 다운로드 방법 주석에 포함
