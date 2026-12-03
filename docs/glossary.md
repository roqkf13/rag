# 용어집 (유비쿼터스 언어)

코드 이름은 이 표와 1:1로 맞춘다. 새 용어가 생기면 코드보다 이 표를 먼저 고친다.

| 용어 | 코드 | DDD 종류 | 컨텍스트 | 불변식·식별자 |
|---|---|---|---|---|
| 약관 | `PolicyDocument` | 애그리거트 루트 | policy | 부(Part) 이름이 겹치지 않는다 |
| 부(주계약·특약·별표·안내) | `Part`, `PartKind` | 엔티티 | policy | 식별자 = 정식 이름 |
| 특약 | `Part(kind=RIDER)` | — | policy | — |
| 조항 | `Article` | 엔티티 | policy | 식별자 = (부, 조 제목) |
| 본문 조각 | `Block` | 값 객체 | policy | 쪽 번호 ≥ 1, `kind ∈ {text, table, toc}` |
| 패시지 | `Passage` | 값 객체 | policy (공표된 언어) | 1 ≤ 길이 ≤ 500자, 원문 + 출처(부·조항·쪽) |
| 질문 | `Query` | 값 객체 | retrieval | 비어 있지 않다 |
| 후보 | `Candidate` | 값 객체 | retrieval | — |
| 근거 | `Evidence` | 값 객체 | evaluation | 정규화 후 bigram ≥ 1 |
| 평가 문항 | `EvalItem` | 엔티티 | evaluation | 식별자 = id, 근거 ≥ 1 |
| 제출 | `Submission` | 애그리거트 루트 | evaluation | 문항마다 패시지 1~5개, 각 ≤500자, id 전부, 직렬화 ≤3MB |
| 평가 결과 | `Metrics` | 값 객체 | evaluation | 0 ≤ 각 값 ≤ 1 |
| 실행 기록 | `RunRecord` | 엔티티 | evaluation | 식별자 = run_id, 덧붙이기만 |
| 정규화·bigram·겹침 | `normalize`, `bigrams`, `bigram_coverage` | 공유 커널 | shared | 대회 채점 규칙과 같다 |
| 대회 규칙 값 | `MAX_PASSAGE_CHARS`, `TOP_K` | 공유 커널 | shared | 500, 5 |

## 컨텍스트 맵

```
policy ──(공표된 언어: Passage, Block, Part 이름)──▶ retrieval
policy ──(Block, Part: 개발셋 표집)────────────────▶ evaluation
retrieval ─✕─ evaluation   (서로 모른다; entrypoints가 인바운드 포트로 {id: [패시지 원문]}만 넘긴다)
shared(공유 커널) ◀── 모든 컨텍스트
```

## 헥사곤 (컨텍스트마다 같은 모양 — 프랙탈)

```
          드라이빙 어댑터                         드리븐 어댑터
   entrypoints/cli.py ──▶ ports/inbound ──▶ use_cases ──▶ ports/outbound ◀── adapters/*
                                              │                (PyMuPDF · Kiwi · bm25s ·
                                              ▼                 sentence-transformers · Haiku · 파일)
                                           domain/  (model · services — 순수)
   조립: bootstrap.py 한 곳에서 어댑터를 만들어 유스케이스에 주입한다.
```
의존성 규칙은 `tests/architecture/test_dependency_rule.py`가 import를 읽어 강제한다.
