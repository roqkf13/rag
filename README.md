# 보험 약관 RAG 검색 대회 — 제출 코드

하이미디어 AI심화과정 2주차 RAG 검색 대회. `policy.pdf`(신한 치아보험 약관 294쪽)만 근거로, 질문 250개마다
근거 패시지 Top-5를 찾아 `submission.json`을 만든다. 모든 검색 결과는 코드가 자동으로 만든다.

## 이 저장소에 없는 것

- 대회 운영진 자료: `policy.pdf`, 대회 질문 파일(`submission_template.json`), 강의자료, 베이스라인 코드. 실행하려면 직접 받아 `data/raw/`에 둔다.
- 대회 질문 250개가 들어 있는 산출물: 제출 파일(`submission.json`, `runs/<run_id>/`), Haiku 응답 캐시(`artifacts/llm_cache/`), 임베딩 캐시(`artifacts/emb/`).
  아래에서 이 경로를 가리키는 부분은 대회 자료를 두고 직접 실행했을 때 생기는 파일이다.
- 그래서 대회 자료 없이 테스트를 돌리면 `tests/test_bootstrap.py`의 8개가 `data/raw/policy.pdf`가 없어 실패하고, 일부는 건너뛴다
  (2026-12-03 이 저장소 그대로: 204 통과 · 15 건너뜀 · 8 실패).

들어 있는 것: 코드와 테스트, 설계·계획 문서(`docs/`), 실행 기록(`runs.csv`, `leaderboard.csv`), 평가셋(`data/dev/*.jsonl`),
2026-12-02 분석 스크립트와 결과(`artifacts/analysis/2026-12-02/`). 평가셋은 PDF 블록에서 Haiku로 만든 질문이라 약관 문장이 그대로 들어 있다.
분석 스크립트는 Haiku 응답 캐시가 있어야 그대로 다시 돌아간다.

## 실행 방법

```bash
# 0. 환경 (WSL2 · Python 3.14 · RTX 3050 6GB)
python3 -m venv .venv
TMPDIR=~/.cache/pip-tmp .venv/bin/pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt

# 1. 대회 자료를 data/raw/ 에 둔다: policy.pdf, submission_template.json

# 2. (한 번) 개발셋·홀드아웃 만들기 — Haiku(claude-haiku-5-5), .env 의 CLAUDE_API_KEY 필요
.venv/bin/python run.py devset --n-dev 200 --n-holdout 100 --seed 42

# 2-1. (한 번) 추가 평가셋 — 만든 명령 그대로(data/dev/*.jsonl)
.venv/bin/python run.py evalset --name holdout2 --n 150 --seed 7 --exclude dev,holdout
.venv/bin/python run.py augment --sets dev,holdout,holdout2          # *_multi: 다른 부의 같은 조항도 정답
.venv/bin/python run.py evalset --name dev_long --n 150 --seed 11 --exclude "" --long
.venv/bin/python run.py evalset --name dev_long2 --n 150 --seed 12 --exclude dev_long --exclude-by evidence --min-block 200 --long
.venv/bin/python run.py evalset --name plain_pilot --n 30 --seed 21 --exclude dev,holdout,holdout2,dev_long,dev_long2 \
    --exclude-by evidence --plain --table-mode cells                  # 실제 대회 질문 모양(1단계)
.venv/bin/python run.py evalset --name plain --n 175 --seed 31 --exclude plain_pilot --exclude-by evidence --plain --table-mode cells

# 3. 프리셋으로 검색 → 개발셋 채점 → runs.csv 기록 (+ 제출 파일)
.venv/bin/python run.py eval --preset <프리셋> --change "이번에 바꾼 것" --splits dev,holdout --submit

# 테스트
.venv/bin/python -m pytest                     # 모델 없이 도는 테스트 전부
RAG_MODEL_TESTS=1 .venv/bin/python -m pytest   # 모델을 내려받는 어댑터 테스트까지
```

산출물: `runs/<run_id>/submission.json`(제출 파일), `runs/<run_id>/{dev,holdout}_preds.jsonl`(문항별 예측·첫 정답 순위),
`runs/<run_id>/config.json`(프리셋 + 코드·PDF·대회 질문 파일 지문 · 장치 · 기본값까지 포함한 설정), 실행 기록 `runs.csv`.

## 구조 — DDD · 헥사고날 · 클린 아키텍처 · 프랙탈

```
policy_rag/
  shared/      공유 커널: 대회 채점과 같은 정규화·bigram, 대회 규칙 값, 실행 지문, Haiku 캐시 어댑터
  policy/      약관 컨텍스트: PDF → 부(주계약·특약·별첨·안내)·조항·블록 → 패시지(≤500자)
  retrieval/   검색 컨텍스트: BM25(Kiwi) · 임베딩 · RRF · 특약 판별 · 재순위 · 중복 제거
  evaluation/  평가 컨텍스트: 근거 판정·MRR@5, 개발셋 생성, 제출 검증, 실행 기록
  bootstrap.py 조립 루트(어댑터를 만드는 유일한 곳) · presets.py 실험 프리셋
  entrypoints/cli.py  드라이빙 어댑터(인바운드 포트만 호출)
```

컨텍스트마다 `domain/ → application/(ports/inbound · ports/outbound · use_cases) → adapters/`가 반복된다.
의존성 규칙은 `tests/architecture/test_dependency_rule.py`가 import를 읽어 강제한다. 용어는 `docs/glossary.md`.

## 대회 규칙을 지키는 방법

| 규칙 | 코드 |
|---|---|
| 패시지 ≤500자, 질문당 1~5개, id 전부, 3MB 이하 | `Passage`·`Submission` 값 객체가 생성 시 거부 → 어긴 제출 파일은 만들어지지 않는다 |
| 근거 자료는 약관 PDF만 | 색인 대상은 `policy.pdf`에서 뽑은 패시지뿐 |
| 평가셋 근거를 사람이 찾아 넣지 않기 · 하드코딩 금지 | 질문 250개는 검색에만 쓰고 라벨링하지 않는다. 튜닝은 PDF에서 따로 만든 개발셋으로만 |
| 모델·도구·설정 기록 | `runs.csv`(프리셋 설정 JSON · 패시지 지문 · 개발셋 지문) + `runs/<id>/config.json` |
| 같은 코드로 재현 | 고정 시드, Haiku 응답 파일 캐시(`artifacts/llm_cache/`), 임베딩 캐시. 후보 A를 다시 만들어 제출 파일이 바이트까지 같음을 확인했다 |

## 사용한 모델·도구

| 단계 | 도구 · 모델 | 설정 |
|---|---|---|
| PDF 파싱 | PyMuPDF 2.2 (`get_text("dict")`, 북마크 `get_toc()`) | 꼬리말 제거, 조항·표·목차 판별 — 규칙은 `policy/domain/services.py` 머리말 |
| 분할 | 자체 `PassageSegmenter` | 조항 단위 ≤500자, 긴 조항은 줄·문장 경계 창 + 150자 겹침, 150자 미만은 같은 부 이웃과 합침 |
| 어휘 검색 | kiwipiepy 0.25 형태소(내용어) + bm25s 0.3 | 색인 텍스트 = 「부 이름 + 조항 제목 + 원문」 |
| 의미 검색 | `nlpai-lab/KURE-v1` (sentence-transformers 6.3, fp16 GPU) | 코사인, 임베딩 캐시 `artifacts/emb/` |
| 융합 | RRF (k=60) | 후보 30개 |
| 재순위 | `BAAI/bge-reranker-v2-m3` (CrossEncoder, fp16 GPU) | 입력 = 질문 × 색인 텍스트 |
| 중복 제거 | 글자 bigram 겹침 ≥0.7이면 뒤의 것 제외 | 대회 채점과 같은 정규화 |
| (후보 B) 2단계 재순위 | `claude-haiku-5-5` (effort low, 구조화 출력) | 교차 인코더 상위 8개를 목록형으로 다시 줄 세움, 응답은 파일 캐시 |
| 개발셋 생성 | `claude-haiku-5-5` | PDF 블록에서 부별 층화 표집(seed 42) → 질문·근거, 근거가 원문에 그대로 있는 것만 |

실험 프리셋은 `policy_rag/presets.py`의 `PRESETS`에 한 가지씩 바꿔 쌓았다. 채택 규칙: 개발셋 MRR@5가 오르면 채택, 아니면 이전 설정에서 다시.

## 결과

개발셋 185문항 · 홀드아웃 97문항(PDF에서 Haiku로 만든 질문, 1회 측정). 평가셋 250문항의 근거는 라벨링하지 않았다.

| 후보 | 프리셋 | dev MRR@5 | holdout MRR@5 | 리더보드 MRR@5 · Hit@1 · Hit@5 | 비고 |
|---|---|---|---|---|---|
| 베이스라인 재현 | `baseline` | 0.694 | — | 0.5321 · 0.44 · 0.68 (운영진 베이스라인) | 개발셋이 실제 평가셋보다 쉽다(LLM이 원문을 보고 만든 질문) |
| A (로컬 모델만) | `dedup` | 0.951 | 0.895 | 0.9085 · 0.856 · 0.984 (2026-12-01 14:14 제출) | `runs/1201-132526-dedup-32a355/submission.json` |
| B (+Haiku 2단계) | `haiku8` | 0.967 | 0.962 | 0.9565 · 0.936 · 0.988 (2026-12-01 14:34 제출) | `runs/1201-143355-haiku8-f74248/submission.json`. 대회 질문을 Anthropic API로 보냈다(사용자 판단) |
| C (B + 표 인식) | `haiku8-cells` | 0.972 | 0.961 | 0.9583 · 0.940 · 0.988 (2026-12-01 17:02 제출) | `runs/1201-164053-haiku8-cells-dc94d0/submission.json`. holdout2 0.938 |
| **D** (C + 패시지 500자 넓히기) | `cells-expand500` | 0.972 | 0.961 | **0.9633 · 0.944 · 0.992** (2026-12-01 17:34 제출, 1위) | 루트 `submission.json`(최종). 우리 평가셋에선 변화 0, 리더보드에서만 +0.005 |

- 제출 후보 B 만들기(대회 질문 250개가 Anthropic API로 나간다 — 규칙 확인 뒤): `.venv/bin/python run.py eval --preset haiku8 --splits dev,holdout --submit --allow-external-llm --change "제출 후보 B"`
  `--allow-external-llm`이 없으면 아무것도 보내지 않고 멈춘다. Haiku 호출이 하나라도 실패하면 제출 파일을 만들지 않는다.
- 리더보드 점수 기록: `.venv/bin/python run.py lb --run-id <run_id> --mrr5 0.xx --hit1 0.xx --hit5 0.xx`
  (`leaderboard.csv`에 덧붙는다 — `runs.csv`는 고치지 않는다)

## 개선 시도 (B 제출 뒤)

개선용 셋 = 개발셋 + 홀드아웃(282문항, 가중 평균 MRR@5). 한 번 본 홀드아웃은 개선용으로 돌리고, 최종 확인은 기존 셋과 다른 쪽에서 새로 만든 holdout2(67문항)로 했다.

| 프리셋 | B에서 바꾼 것 | 개선용 282 | 판정 |
|---|---|---|---|
| `haiku8` (B) | — | **0.9655** | 기준 |
| `haiku12` | Haiku가 보는 후보 8 → 12개 | 0.9647 | 기각(잡음 범위) |
| `haiku8-med` | Haiku effort low → medium | 0.9637 | 기각 |
| `haiku8-contained` | 중복 제거를 「뒤 패시지가 앞에 담길 때만」 | 0.9655 | 차이 없음 |
| `haiku8-2pass` | 순서를 뒤집어 한 번 더 묻고 순위 합 | 0.9511 | 기각 — 교차 인코더 순서로 보여 주는 것이 Haiku에게 단서였다 |
| `haiku8-cells` | 표를 PyMuPDF 표 인식(`find_tables`)으로 칸 단위로 읽음 | **0.9679** | 채택(holdout2 0.9353 → 0.9378) → 후보 C, 리더보드 0.9565 → 0.9583 |
| `cells-v2` | (cells 위) Haiku 지침에 「안내 자료가 아니면 본문 조항 우선」 규칙 | 0.9625 | 기각 — 정답이 본문에 있는 문항도 떨어졌다(0.9652 → 0.9555) |
| `cells-expand500` | (cells 위) 고른 패시지를 같은 부의 앞뒤 원문으로 500자까지 넓혀 제출 | 0.9679 (같음) | 예외 채택 — 근거 포함률이 줄 수 없다. 우리 평가셋에선 바뀐 문항 0, **리더보드 0.9583 → 0.9633** |
| `cells-h60` | (cells 위) 「N. 제목」 여백 한계 50 → 60(별첨1 「7.」 인식) | 0.9673 | 기각 — 바뀐 1문항(d101)은 무관한 요약서 문항으로 잡음 |
| `widen-first` | (D 위) 후보 30개를 먼저 500자로 넓힌 뒤 교차 인코더·Haiku가 판정 | 0.9633 | 기각 — 개발셋 Hit@1은 올랐지만 홀드아웃 0.9493·holdout2 0.9204로 내려감 |
| `expand-forward` | (D 위) 넓힐 몫을 앞 25%·뒤 75%로 | 0.9679 (같음) | 후보 F — 리더보드 0.9633으로 D와 같음(넓히기 이득은 방향이 아니라 길이) |
| `rewrite` | (D 위) Haiku가 질문을 약관 용어 검색어로 바꿔 함께 검색(판정은 원래 질문) | 0.9676 | 후보 G — holdout2 0.9378 → 0.9602였지만 **리더보드 0.9590**(D보다 Hit@1 3문항 낮음) → 기각 |
| `guard30` | (D 위) 교차 인코더 1·2위 점수 차 ≥0.3이면 Haiku가 1위를 못 뒤집게 | 0.9688 | 후보 H — 시뮬레이션·우리 셋 +2문항이었지만 **리더보드 0.9613**(Hit@1 1문항 낮음) → 기각 |
| `wide-view` | (D 위) Haiku에게만 500자로 넓힌 글을 보여 줌 | 0.9608 | 기각 — 긴 근거셋 포함 네 셋 모두 1위 1~2문항 하락 |
| `same-article` | (D 위) Haiku 1위와 같은 조항의 후보가 상위 8개에 더 있으면 그중 교차 인코더 최고점을 1위로 | — | 기각 — 긴 근거셋(표본 0)에선 +4였지만 새 데이터(다른 Haiku 표본·다른 셋)에서 얻음 3 · 잃음 13 |

- 2026-12-02: 긴 근거 평가셋 `dev_long`(두 가지를 묻는 질문, 근거 중앙값 206자)을 만들었다 — 넓히기(C → D) 효과를 잡아내는, 리더보드에 가장 가까운 셋(D Hit@1 0.952 대 리더보드 0.944).

- 2026-12-02: 평가셋을 대회 규칙(특약명 없는 문항은 다른 부의 같은 조항도 정답)에 맞게 보강한 `*_multi`를 만들었다 — D·G 모두 점수 변화 없음.
- 2026-12-02: Hugging Face 모델 판을 고정했다(`presets.MODEL_REVISIONS`) — 오프라인으로 D를 다시 만들어 바이트 동일 확인.
- 2026-12-02: 리더보드에 낸 후보 7개로 평가셋의 눈금을 확인했다 — 긴 근거셋이 리더보드 순서를 가장 잘 맞혀(상위권 6/7, 기존 셋 3/7) 287문항(`dev_long` + `dev_long2`)으로 늘려 주 기준으로 삼았다.
  LLM 위에 얹는 결정적 규칙은 같은 Haiku 캐시 위의 짝 비교(얻음·잃음)를 다른 Haiku 표본·다른 셋에서 다시 재 판정한다.

- holdout2(67): A 0.893 · B 0.935 — 리더보드 차이(+0.048)와 같은 방향.
- 표 인식의 「담김 상한」(pymupdf4llm 원문 구간을 패시지 하나가 70% 이상 담는 비율)은 0.817 → 0.821, 표 행만은 0.996 그대로 —
  채점은 bigram 순서를 보지 않아 행이 섞여도 담김은 같았고, 이득은 검색 모델이 읽기 좋아진 데서 나온다.

## Run 기록 표

`.venv/bin/python run.py report`로 `runs.csv` + `leaderboard.csv`에서 만든다(아래는 2026-12-02 12시 기준. 추가 평가셋 점수는 `runs.csv`의 `extra_splits` 열).

| run_id | preset | change | dev_mrr5 | holdout_mrr5 | lb_mrr5 |
|---|---|---|---|---|---|
| 1201-120401-baseline-afdb2e | baseline | 베이스라인 재현: 쪽 단위 500/100, e5-small, Top-5 (리더보드 0.5321) | 0.6940 |  |  |
| 1201-120437-article-e5s-5650ad | article-e5s | article-e5s | 0.7547 |  |  |
| 1201-120448-article-bm25-5b0477 | article-bm25 | article-bm25 | 0.8464 |  |  |
| 1201-120505-hybrid-e5s-babe56 | hybrid-e5s | hybrid-e5s | 0.8286 |  |  |
| 1201-120633-hybrid-bgem3-59ae06 | hybrid-bgem3 | 임베딩 모델 e5-small → bgem3 (하이브리드 유지) | 0.8489 |  |  |
| 1201-120727-hybrid-kure-ada11a | hybrid-kure | 임베딩 모델 e5-small → kure (하이브리드 유지) | 0.8775 |  |  |
| 1201-121008-kure-rerank-7f2bfa | kure-rerank | 재순위기 추가: bge-reranker-v2-m3, 후보 30개 | 0.9502 |  |  |
| 1201-121245-rider-filter-ed97df | rider-filter | 특약 라우팅 filter: 질문이 특약(또는 주계약)을 이름으로 가리키면 그 부 우선 | 0.9448 |  |  |
| 1201-121511-rider-prefer-cd0da8 | rider-prefer | 특약 라우팅 prefer: 질문이 특약(또는 주계약)을 이름으로 가리키면 그 부 우선 | 0.9448 |  |  |
| 1201-122029-kure-rerank-22f5e0 | kure-rerank | 재측정: 엄격(특약 지정) 지표 추가 후 kure-rerank | 0.9502 |  |  |
| 1201-122307-rider-filter-86a330 | rider-filter | 특약 라우팅 filter 재측정: 「주계약」 언급 라우팅 끔(route_main=False), 엄격 지표 포함 | 0.9502 |  |  |
| 1201-122540-rider-prefer-af0f46 | rider-prefer | 특약 라우팅 prefer 재측정: 「주계약」 언급 라우팅 끔(route_main=False), 엄격 지표 포함 | 0.9502 |  |  |
| 1201-122903-dedup-1f3042 | dedup | 중복 제거 켬: 겹침 0.7 이상인 패시지는 하나만 | 0.9505 |  |  |
| 1201-123251-cand50-57c4b1 | cand50 | 재순위 후보 30 → 50 | 0.9488 |  |  |
| 1201-123531-overlap250-7f55bc | overlap250 | 긴 조항 창 겹침 150 → 250자 | 0.9436 |  |  |
| 1201-123941-rerank-ko-db9319 | rerank-ko | 재순위기 bge-reranker-v2-m3 → 한국어 미세조정판 dragonkue/bge-reranker-v2-m3-ko | 0.9380 |  |  |
| 1201-124940-haiku8-4e4ee9 | haiku8 | Haiku 2단계 재순위: 교차 인코더 상위 8개를 claude-haiku-5-5가 다시 줄 세움 | 0.9673 |  |  |
| 1201-125710-dedup-991a72 | dedup | 제출 후보 A(로컬 모델만): dedup — 홀드아웃 확인 + 대회 질문 250개 제출 파일 | 0.9505 | 0.8952 |  |
| 1201-130237-haiku8-4e4ee9 | haiku8 | 제출 후보 B: haiku8 홀드아웃 확인(대회 질문은 보내지 않음) |  | 0.9622 |  |
| 1201-132526-dedup-32a355 | dedup | 재현 확인: 리뷰 반영(지문 확장·조립 루트 정리) 뒤 후보 A 다시 생성 | 0.9505 | 0.8952 | 0.9085 |
| 1201-143355-haiku8-f74248 | haiku8 | 제출 후보 B: haiku8 — 대회 질문 250개를 Haiku로 재순위(사용자 허락 2026-12-01) | 0.9673 | 0.9622 | 0.9565 |
| 1201-145515-haiku12-0521aa | haiku12 | 개선 실험: Haiku 재순위 후보 8 → 12개 | 0.9741 | 0.9467 |  |
| 1201-151209-haiku8-med-f585f8 | haiku8-med | 개선 실험: Haiku effort low → medium | 0.9698 | 0.9522 |  |
| 1201-151605-haiku8-contained-d8a65d | haiku8-contained | 개선 실험: 중복 제거 방식 symmetric → contained(뒤 패시지가 앞에 담길 때만 뺌) | 0.9673 | 0.9622 |  |
| 1201-153043-haiku8-2pass-c6e760 | haiku8-2pass | 개선 실험: Haiku에 순서를 뒤집어 한 번 더 묻고 순위 합으로 합침(passes 1 → 2) | 0.9536 | 0.9462 |  |
| 1201-153229-dedup-fc118e | dedup | 최종 확인: 후보 A를 새 홀드아웃(holdout2, 기존 셋과 다른 쪽 67문항)으로 |  |  |  |
| 1201-153628-haiku8-40a304 | haiku8 | 최종 확인: 후보 B를 새 홀드아웃(holdout2)으로 |  |  |  |
| 1201-155451-dedup-cells-90f91b | dedup-cells | 개선 실험: 표를 PyMuPDF 표 인식(find_tables)으로 칸 단위로 읽음(A 기준) | 0.9524 | 0.8900 |  |
| 1201-160715-haiku8-cells-22d913 | haiku8-cells | 개선 실험: 표를 PyMuPDF 표 인식(find_tables)으로 칸 단위로 읽음(B 기준) | 0.9718 | 0.9605 |  |
| 1201-162635-cells-v2-ebcf29 | cells-v2 | 개선 실험: Haiku 지침 v1 → v2(안내 자료를 가리키지 않으면 본문 조항을 요약서·가이드북보다 앞에), 기준 haiku8-cells | 0.9680 | 0.9519 |  |
| 1201-164053-haiku8-cells-dc94d0 | haiku8-cells | 제출 후보 C: haiku8-cells(B + 표 인식) — 대회 질문 250개를 Haiku로 재순위(사용자 허락 방식 그대로) | 0.9718 | 0.9605 | 0.9583 |
| 1201-171612-cells-expand500-d4e671 | cells-expand500 | 개선 실험: 고른 패시지를 같은 부의 앞뒤 원문으로 500자까지 넓혀 제출(순위·Haiku 입력은 그대로), 기준 haiku8-cells | 0.9718 | 0.9605 |  |
| 1201-172322-cells-h60-6b461f | cells-h60 | 개선 실험: 「N. 제목」 소제목 여백 한계 50 → 60(별첨1 「7. 전문보험계약자 관련 규정」 인식), 기준 haiku8-cells | 0.9709 | 0.9605 |  |
| 1201-173256-cells-expand500-f45043 | cells-expand500 | 제출 후보 D: C + 패시지 500자 넓히기(순위·Haiku 입력 그대로, 근거 포함률은 줄 수 없음) | 0.9718 | 0.9605 | 0.9633 |
| 1201-175823-widen-first-d87c1c | widen-first | Hit@1 개선 실험: 후보 30개를 먼저 500자로 넓힌 뒤 교차 인코더·Haiku가 판정(기준 D = cells-expand500) | 0.9707 | 0.9493 |  |
| 1201-180737-expand-forward-68fd8c | expand-forward | 제출 후보 F: D에서 넓히는 방향만 바꿈(늘릴 몫의 앞쪽 25%·뒤쪽 75%), 리더보드로만 확인 가능 | 0.9718 | 0.9605 | 0.9633 |
| 1202-092619-rewrite-56e54d | rewrite | Hit@1 개선 실험 1: Haiku 질의 재작성(약관 용어 검색어를 더 만들어 RRF로 함께 검색, 판정은 원래 질문), 기준 D = cells-expand500 | 0.9695 | 0.9639 |  |
| 1202-094709-rewrite-56e54d | rewrite | 제출 후보 G: D + Haiku 질의 재작성(holdout2 0.9378 → 0.9602, 일상 표현 0.912 → 0.929) | 0.9695 | 0.9639 | 0.9590 |
| 1202-095421-cells-expand500-583450 | cells-expand500 | 보강 평가셋(_multi: 특약명 없는 문항에 다른 부의 같은 조항을 근거로 추가)으로 재측정: cells-expand500 |  |  |  |
| 1202-100020-rewrite-2af548 | rewrite | 보강 평가셋(_multi: 특약명 없는 문항에 다른 부의 같은 조항을 근거로 추가)으로 재측정: rewrite |  |  |  |
| 1202-100611-cells-expand500-62afa1 | cells-expand500 | 재현 확인: 모델 판(revision) 고정 후 D 다시 생성(오프라인, 캐시만) |  |  |  |
| 1202-104626-guard30-ba11f6 | guard30 | 제출 후보 H: D + 1위 보호 규칙(교차 인코더 1·2위 점수 차 ≥0.3이면 Haiku가 뒤집지 못함) |  |  | 0.9613 |
| 1202-110224-cells-expand500-a03c47 | cells-expand500 | 긴 근거 평가셋(dev_long, 근거 중앙값 206자) 측정: cells-expand500 |  |  |  |
| 1202-110539-haiku8-cells-49043f | haiku8-cells | 긴 근거 평가셋(dev_long, 근거 중앙값 206자) 측정: haiku8-cells |  |  |  |
| 1202-110848-guard30-591bcf | guard30 | 긴 근거 평가셋(dev_long, 근거 중앙값 206자) 측정: guard30 |  |  |  |
| 1202-114115-wide-view-bbde7e | wide-view | 순위 판단 실험: Haiku에게만 같은 부 앞뒤 원문으로 500자 넓힌 글을 보여 줌(교차 인코더·중복 제거는 원래 패시지), 기준 D |  |  |  |

