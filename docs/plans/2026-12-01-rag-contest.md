# 보험 약관 RAG 검색 대회 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** policy.pdf만으로 질문 250개의 근거 패시지 Top-5를 찾아 `submission.json`을 만드는 재현 가능한 검색 파이프라인과, 리더보드 전에 점수를 재는 로컬 평가 체계.

**Architecture:** DDD + 헥사고날(포트와 어댑터) + 클린 아키텍처 + 프랙탈 구조. 바운디드 컨텍스트 셋(`policy` 약관 · `retrieval` 검색 · `evaluation` 평가)과 공유 커널(`shared`)이 모두 같은 모양 `domain/ → application/(ports/inbound · ports/outbound · use_cases) → adapters/`를 반복하고, 의존은 안쪽으로만 향한다. 도메인 모델(애그리거트 · 엔티티 · 값 객체)이 불변식을 지키고, 바깥 라이브러리는 `adapters/`의 드리븐 어댑터(ACL) 뒤에만 있다. 들어오는 쪽은 `entrypoints/cli.py`(드라이빙 어댑터)가 인바운드 포트만 부르고, 조립은 `bootstrap.py` 한 곳.

**Tech Stack:** Python 3.14 (`.venv`), PyMuPDF, kiwipiepy, bm25s, sentence-transformers(+torch cu126), anthropic(`claude-haiku-5-5`), pytest.

**Spec:** `docs/specs/2026-12-01-rag-contest-design.md` · **용어집:** `docs/glossary.md`(Task 1에서 만든다)

## 유비쿼터스 언어

| 용어 | 코드 | DDD 종류 | 불변식·식별자 |
|---|---|---|---|
| 약관 | `PolicyDocument` | 애그리거트 루트 | 부(Part) 이름이 겹치지 않는다 |
| 부(주계약·특약·별표·안내) | `Part`, `PartKind` | 엔티티 | 식별자 = 정식 이름 |
| 특약 | `Part(kind=RIDER)` | — | — |
| 조항 | `Article` | 엔티티 | 식별자 = (부, 조 제목) |
| 본문 조각 | `Block` | 값 객체 | 쪽 번호 ≥ 1, `kind ∈ {text, table, toc}` |
| 패시지 | `Passage` | 값 객체 | 1 ≤ 길이 ≤ 500자, 원문 + 출처(부·조항·쪽) |
| 질문 | `Query` | 값 객체 | 비어 있지 않다 |
| 후보 | `Candidate` | 값 객체 | — |
| 근거 | `Evidence` | 값 객체 | 비어 있지 않다(정규화 후 bigram ≥ 1) |
| 평가 문항 | `EvalItem` | 엔티티 | 식별자 = id |
| 제출 | `Submission` | 애그리거트 루트 | 문항마다 패시지 1~5개, 각 ≤500자, id 전부, 직렬화 ≤3MB |
| 평가 결과 | `Metrics` | 값 객체 | 0 ≤ 각 값 ≤ 1 |
| 실행 기록 | `RunRecord` | 엔티티 | 식별자 = run_id, 덧붙이기만 |

## 컨텍스트 맵

```
policy ──(공표된 언어: Passage, Block, Part 이름)──▶ retrieval
policy ──(Block: 개발셋 표집)──────────────────────▶ evaluation
retrieval ─✕─ evaluation   (서로 모른다; entrypoints가 인바운드 포트로 {id: [패시지 원문]}만 넘긴다)
shared(공유 커널: normalize, bigrams) ◀── 모든 컨텍스트
```
도메인 이벤트는 쓰지 않는다 — 한 프로세스에서 도는 배치 파이프라인이라 얻는 것이 없다(YAGNI).

## 구조 (프랙탈 헥사곤 — 컨텍스트마다 같은 모양)

```
policy_rag/
  shared/                          # 공유 커널
    domain/text.py                 #   normalize, bigrams
    adapters/llm_cache.py          #   CachedHaiku (anthropic + 파일 캐시)
    adapters/jsonl.py
  policy/                          # 약관 컨텍스트
    domain/model.py                #   PolicyDocument, Part, PartKind, Article, Block, Passage, RawLine
    domain/services.py             #   StructureInterpreter(RawLine→PolicyDocument), PassageSegmenter(분할 정책)
    application/ports/inbound.py   #   InterpretPolicyPort, SegmentPassagesPort(Protocol) — 유스케이스 계약
    application/ports/outbound.py  #   PdfReader, PolicyRepository(Protocol) — 바깥에 바라는 것
    application/use_cases.py       #   InterpretPolicy, SegmentPassages (인바운드 포트 구현)
    adapters/pymupdf_reader.py     # ACL: PyMuPDF dict → RawLine
    adapters/jsonl_policy_repository.py
  retrieval/                       # 검색 컨텍스트
    domain/model.py                #   Query, Candidate, RetrievalConfig
    domain/services.py             #   RankFusion(rrf), RiderResolver(질문→특약), Deduplicator
    application/ports/inbound.py   #   RetrievePassagesPort
    application/ports/outbound.py  #   LexicalIndex, DenseIndex, Reranker(Protocol)
    application/use_cases.py       #   RetrievePassages
    adapters/bm25_kiwi.py
    adapters/dense_st.py
    adapters/cross_encoder.py
    adapters/haiku_reranker.py     # (Task 6)
  evaluation/                      # 평가 컨텍스트
    domain/model.py                #   Evidence, EvalItem, Submission, Metrics, RunRecord
    domain/services.py             #   EvidenceJudge(coverage·hit), MetricsCalculator, DevSetSampler
    application/ports/inbound.py   #   BuildDevSetPort, EvaluateRunPort, ExportSubmissionPort
    application/ports/outbound.py  #   QuestionWriter, EvalSetRepository, RunLog(Protocol)
    application/use_cases.py       #   BuildDevSet, EvaluateRun, ExportSubmission
    adapters/haiku_question_writer.py  # ACL: LLM JSON → EvalItem 후보
    adapters/jsonl_eval_set_repository.py
    adapters/csv_run_log.py
  bootstrap.py                     # 조립 루트: 어댑터를 만들어 유스케이스에 주입하고 인바운드 포트를 돌려준다
  entrypoints/cli.py               # 드라이빙 어댑터: argparse → 인바운드 포트만 호출
run.py                             # 한 줄: entrypoints.cli.main()
tests/                             # policy_rag/와 같은 모양
  architecture/test_dependency_rule.py
```

## Global Constraints

- **의존성 규칙(테스트로 강제):**
  - `domain/` → 표준 라이브러리, 같은 컨텍스트 `domain/`, `shared/domain`만
  - `application/` → 위 + 같은 컨텍스트 `application/`
  - `adapters/` → 같은 컨텍스트 `domain/`·`application/ports/outbound`·`shared/` + 서드파티. **서드파티를 import하는 곳은 `adapters/`뿐**(드리븐 어댑터 = 아웃바운드 포트 구현)
  - `entrypoints/`는 인바운드 포트·`bootstrap`·도메인 모델만 import한다(유스케이스 구현·어댑터를 직접 모른다)
  - 어댑터를 import하는 곳은 `bootstrap.py` 하나뿐이다
  - `domain/`은 `application/`을 import하지 않는다
  - 컨텍스트 사이에는 **다른 컨텍스트의 `domain/model.py`만** import할 수 있다(공표된 언어). `retrieval` ↔ `evaluation`은 서로 import하지 않는다
- **DDD:** 불변식은 값 객체·애그리거트 생성자에서 검사해 어기면 `ValueError`(잘못된 상태를 만들 수 없게). 값 객체는 `@dataclass(frozen=True)`. 리포지토리 인터페이스는 아웃바운드 포트(`application/ports/outbound.py`), 구현은 `adapters/`. 외부 응답은 ACL 어댑터에서 도메인 모델로 번역하고, 번역이 안 되면 버리고 센다.
- **SOLID:** SRP(바뀌는 이유 하나), OCP(새 검색기·재순위기는 어댑터 추가로), LSP(같은 포트 구현은 바꿔 끼워도 테스트 통과), ISP(포트는 메서드 1~2개), DIP(유스케이스는 생성자로 아웃바운드 포트를 주입받고, 바깥은 인바운드 포트로만 부른다).
- **클린 코드:** 유비쿼터스 언어 그대로 이름 짓기, 함수는 한 가지 일, 이름 붙은 상수(`MAX_PASSAGE_CHARS = 500`, `HIT_THRESHOLD = 0.7`, `TOP_K = 5`, `MAX_SUBMISSION_BYTES = 3_000_000`), domain은 부수효과 없음, domain·application 테스트는 가짜 포트로 모델·API 없이 돈다.
- 제출 패시지는 PDF 원문 그대로(메타데이터 접두어는 색인용 `index_text`에만).
- 평가 질문 250개의 근거를 사람·LLM이 찾아 라벨링하지 않는다. 질문별 하드코딩 금지. 튜닝은 개발셋으로만.
- LLM은 `claude-haiku-5-5`만, 키는 `.env`의 `CLAUDE_API_KEY`, 출력은 `artifacts/llm_cache/`에 캐시.
- 실행은 `.venv/bin/python`. `data/raw/`는 읽기만. `runs.csv`는 덧붙이기만, `--change` 필수, `utf-8-sig`.
- 저장소가 git이 아니므로 커밋 단계는 없다.

## Review Focus

1. **쪽 경계에 걸친 조항** — 다음 쪽으로 이어져도 같은 `Article`이어야 한다. → Task 2 `test_article_spans_pages_joined`.
2. **특약명 표기 변형** — `특약Ⅱ`/`특약II`, 띄어쓰기, 접미어(`A10`). → Task 5 `test_rider_resolver_variants`.
3. **표 행이 패시지 경계에서 잘림** — 분류표 코드 질문. → Task 3 `test_table_rows_not_split_midrow`.
4. **Top-5 안의 겹치는 패시지** → Task 5 `test_deduplicator_overlapping`.
5. **규칙을 어긴 제출** — 6개·501자·빈 목록·누락 id는 `Submission`이 만들어지지 않는다. → Task 1 `test_submission_invariants_*`.

---

### Task 1: 뼈대 · 용어집 · 의존성 규칙 · 채점 도메인

**Files:**
- Create: 위 구조의 빈 패키지(`__init__.py`), `pytest.ini`(`pythonpath = .`), `docs/glossary.md`(위 표 + 컨텍스트 맵 + 헥사곤 그림: 인바운드 포트 ↔ 유스케이스 ↔ 아웃바운드 포트)
- Create: `shared/domain/text.py`, `evaluation/domain/model.py`, `evaluation/domain/services.py`
- Test: `tests/architecture/test_dependency_rule.py`, `tests/shared/domain/test_text.py`, `tests/evaluation/domain/test_model.py`, `tests/evaluation/domain/test_services.py`

**Interfaces:**
- Produces:
  - `normalize(s: str) -> str` — NFKC, 공백·문장부호(유니코드 범주 P*·S*) 제거 / `bigrams(s: str) -> Counter[str]`
  - `Evidence(text: str)`, `EvalItem(id: str, question: str, evidences: tuple[Evidence, ...], part: str | None, style: str, src_page: int)`
  - `Submission.create(entries: Mapping[str, Sequence[str]], expected_ids: Sequence[str]) -> Submission` — 불변식 위반 시 `ValueError`(메시지에 문항 id), `.to_json() -> str`
  - `Metrics(mrr5: float, hit1: float, hit5: float, n: int)`
  - `EvidenceJudge.coverage(passage: str, evidence: Evidence) -> float` — `sum(min(g[b], p[b])) / sum(g)`, `EvidenceJudge.is_hit(passage, evidences, threshold=HIT_THRESHOLD) -> bool`
  - `MetricsCalculator.calculate(ranked: Mapping[str, Sequence[str]], items: Sequence[EvalItem]) -> tuple[Metrics, dict[str, int | None]]`(문항별 첫 hit 순위)

- [ ] **Step 1: 실패하는 테스트**
  - `test_dependency_rule`: `policy_rag/` 모든 `.py`를 `ast`로 읽어 의존성 규칙 위반을 파일:줄로 보고. tmp_path에 일부러 어긴 모듈(domain이 서드파티 import · entrypoint가 어댑터 import · bootstrap 밖에서 어댑터 import) 세 경우를 만들어 검사가 실제로 잡는지도 확인
  - `normalize("제 3 조(보험금의 지급)") == "제3조보험금의지급"`, `normalize("Ⅱ") == "II"`
  - `coverage("가나다라", "나다라") == 1.0`, `coverage("가나", "가나다") == 0.5`, `coverage("아아", "아아아") == 0.5`
  - 3문항: 첫 hit 순위 1, 3, 없음 → `mrr5 == (1 + 1/3 + 0) / 3`, `hit1 == 1/3`, `hit5 == 2/3`
  - `test_submission_invariants_*`: 패시지 6개 · 501자 · 빈 목록 · `q250` 누락 · 모르는 id 각각 `ValueError`, 정상 250문항은 생성되고 `to_json()`이 3MB 이하
  - `Evidence("…")`(정규화 후 빈 문자열) → `ValueError`
- [ ] **Step 2:** `.venv/bin/python -m pytest -q` → FAIL
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS

### Task 2: 약관 컨텍스트 — 구조 해석

**Files:**
- Create: `policy/domain/{model,services}.py`(해석 부분), `policy/application/ports/{inbound,outbound}.py`, `policy/application/use_cases.py`, `policy/adapters/{pymupdf_reader,jsonl_policy_repository}.py`
- Test: `tests/policy/domain/test_structure_interpreter.py`(가짜 RawLine), `tests/policy/adapters/test_pymupdf_reader.py`(실제 PDF)
- Output: `artifacts/policy.jsonl`

**Interfaces:**
- Produces:
  - `RawLine(page: int, text: str, y0: float, y1: float, size: float, bold: bool)`
  - `Block(text, page, kind)`, `Article(part_name: str, title: str, blocks: tuple[Block, ...])`, `Part(name: str, kind: PartKind, articles: tuple[Article, ...])`, `PolicyDocument(parts: tuple[Part, ...])` + `.riders() -> tuple[Part, ...]`, `.part_names() -> tuple[str, ...]`
  - `StructureInterpreter.interpret(lines: Sequence[RawLine]) -> PolicyDocument`
  - `PdfReader.read_lines(path: str) -> list[RawLine]`, `PolicyRepository.save(doc) / .load() -> PolicyDocument`
  - `InterpretPolicyPort.run(path: str) -> PolicyDocument`(인바운드) ← `InterpretPolicy(reader: PdfReader, repo: PolicyRepository)`가 구현

- [ ] **Step 1: PDF 살펴보기(읽기만)** — 머리말·꼬리말 반복 줄, 목차 쪽, 특약 제목 모양(크기·굵기), 조항 제목 패턴(`^제\s*\d+\s*조`), 표 모양.
- [ ] **Step 2: 실패하는 테스트**
  - 가짜 RawLine: 여러 쪽 같은 위치·같은 글자 줄은 빠진다 / `test_article_spans_pages_joined` / 특약 제목 줄 뒤 조항은 그 `Part` / 같은 이름 `Part` 두 개 → `ValueError`
  - 실제 PDF: `len(doc.riders()) >= 9`, `toc` 블록 1개 이상, 본문 글자 수 합 ≥ 200,000
- [ ] **Step 3:** 구현 — `pymupdf_reader`는 `page.get_text("dict")`를 `RawLine`으로 번역만(ACL), 규칙은 전부 `StructureInterpreter`
- [ ] **Step 4:** PASS, `artifacts/policy.jsonl` 생성

### Task 3: 약관 컨텍스트 — 패시지 분할

**Files:**
- Modify: `policy/domain/{model,services}.py`, `policy/application/use_cases.py`
- Test: `tests/policy/domain/test_passage_segmenter.py`
- Output: `artifacts/passages_<policy>.jsonl`

**Interfaces:**
- Produces: `Passage(id: str, text: str, part_name: str, article_title: str, page: int)` + `.index_text`(`f"{part_name} {article_title}\n{text}"`), `SegmentationPolicy(max_len=500, min_len=150, overlap=150)`, `PassageSegmenter.segment(doc: PolicyDocument, policy) -> list[Passage]`, `SegmentPassagesPort.run(policy) -> list[Passage]`(인바운드) ← `SegmentPassages(repo)`가 구현

- [ ] **Step 1: 실패하는 테스트**
  - `Passage(text="가"*501)` → `ValueError`
  - `min_len` 미만 비율 5% 이하 / 원문 보존: 블록 bigram 99% 이상이 패시지 합집합에 / 500자 이하 조항은 정확히 한 패시지에 통째로 / `test_table_rows_not_split_midrow`
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 — 조항 단위, 길면 문장·줄 경계 창 + `overlap`, 짧으면 같은 부의 이웃 조항과 합침
- [ ] **Step 4:** PASS

### Task 4: 평가 컨텍스트 — 개발셋·홀드아웃

**Files:**
- Modify: `evaluation/domain/services.py`
- Create: `evaluation/application/ports/{inbound,outbound}.py`, `evaluation/application/use_cases.py`(BuildDevSet), `evaluation/adapters/{haiku_question_writer,jsonl_eval_set_repository}.py`, `shared/adapters/llm_cache.py`
- Test: `tests/evaluation/domain/test_dev_set_sampler.py`, `tests/evaluation/application/test_build_dev_set.py`(가짜 QuestionWriter)
- Output: `data/dev/dev.jsonl`(200), `data/dev/holdout.jsonl`(100)

**Interfaces:**
- Consumes: `PolicyDocument`, `Block`(policy 공표된 언어)
- Produces:
  - `QuestionWriter.write(block: Block, part: Part, style: str, mention_rider: bool) -> tuple[str, str] | None`(질문, 근거 원문)
  - `DevSetSampler.sample(doc: PolicyDocument, n: int, seed: int, exclude: set) -> list[tuple[Part, Block]]` — 부별 층화
  - `BuildDevSetPort.run(doc, n_dev, n_holdout, seed) -> tuple[list[EvalItem], list[EvalItem]]`(인바운드) ← `BuildDevSet(writer, repo)`가 구현
- [ ] **Step 1: 실패하는 테스트**
  - 근거가 원 블록에 `coverage == 1.0`이 아니면 문항을 만들지 않고 버린 수를 센다
  - 고정 시드면 두 번 만든 결과가 같다 / dev와 holdout의 원 블록이 겹치지 않는다
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 — 표집 대상은 패시지가 아니라 블록(분할 방식에 끌리지 않게). 질문 유형 5가지(일상 표현·특약 지정·숫자기간·조건예외·분류표)를 돌려 쓰고, 특약 블록은 절반에 특약명을 넣는다
- [ ] **Step 4:** PASS → `--limit 5` 스모크 → 전체 생성, 비용 보고

### Task 5: 검색 컨텍스트 + 평가 실행 + 조립 루트

**Files:**
- Create: `retrieval/domain/{model,services}.py`, `retrieval/application/ports/{inbound,outbound}.py`, `retrieval/application/use_cases.py`, `retrieval/adapters/{bm25_kiwi,dense_st,cross_encoder}.py`
- Modify: `evaluation/application/use_cases.py`(EvaluateRun, ExportSubmission), Create: `evaluation/adapters/csv_run_log.py`, `policy_rag/bootstrap.py`, `policy_rag/entrypoints/cli.py`, `run.py`
- Test: `tests/retrieval/domain/test_services.py`, `tests/retrieval/application/test_retrieve_passages.py`(가짜 포트), `tests/evaluation/adapters/test_csv_run_log.py`, `tests/entrypoints/test_cli.py`(가짜 인바운드 포트`
- Output: `runs/<run_id>/{config.json, dev_preds.jsonl, holdout_preds.jsonl, submission.json, submit_check.html}`, `runs.csv`

**Interfaces:**
- Consumes: `Passage`, `PolicyDocument.part_names()`
- Produces:
  - `Query(text: str, rider: str | None)`, `Candidate(passage_idx: int, score: float)`, `RetrievalConfig(cand: int, rrf_k: int, rider_mode: Literal["filter","boost"] | None, dedup_threshold: float)`
  - `LexicalIndex.search(query: Query, k: int) -> list[Candidate]`, `DenseIndex.search(query: Query, k: int) -> list[Candidate]`, `Reranker.rerank(query: Query, texts: Sequence[str]) -> list[float]`
  - `RankFusion.rrf(lists, k=60) -> list[Candidate]`, `RiderResolver(part_names).resolve(question: str) -> str | None`, `Deduplicator(threshold).keep(texts: Sequence[str]) -> list[int]`
  - `RetrievePassagesPort.run(question: str) -> list[Passage]`(인바운드, 1~5개) ← `RetrievePassages(passages, lexical | None, dense | None, reranker | None, resolver, cfg)`가 구현
  - `bootstrap.build(preset: str) -> App`(`App` = 인바운드 포트 묶음 dataclass), `entrypoints.cli.main(argv, app_factory=bootstrap.build)`
  - `RunLog.append(record: RunRecord) -> None` — 헤더가 다르면 예외
  - `run.py --config <프리셋> --change "<설명>" [--eval dev,holdout] [--submit]`
- [ ] **Step 1: 실패하는 테스트**
  - `test_rider_resolver_variants`: `"보험금 대리청구 지정서비스특약II"`·`"보험금대리청구지정서비스특약Ⅱ에서"` → 같은 특약, 특약명 없는 질문 → `None`
  - `test_deduplicator_overlapping`: coverage 0.7 이상 겹치는 두 패시지가 함께 남지 않는다
  - RetrievePassages(가짜 포트): 결과 1~5개, lexical만·dense만·둘 다 모두 동작(LSP)
  - RunLog: 헤더 다르면 쓰지 않고 예외 / CLI(가짜 `App` 주입): `--change` 없으면 포트를 하나도 부르지 않고 멈춘다
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현 — 프리셋은 `bootstrap.py`의 이름 붙은 dict. 실행 지문 = 프리셋 + 패시지 sha + 개발셋 sha
- [ ] **Step 4:** PASS
- [ ] **Step 5: 눈금 맞추기** — 베이스라인 설정(쪽 단위 500/100, e5-small)을 개발셋으로 재서 리더보드 0.5321과 나란히 적는다

### Task 6: 실험 (한 번에 하나씩)

- [ ] 순서: ① 구조 분할 ② BM25 단독/하이브리드 ③ dense 모델(bge-m3 · KURE-v1 · e5-large) ④ 재순위기(bge-reranker-v2-m3)·후보 수 ⑤ 특약 모드(filter vs boost) ⑥ Haiku 재순위(`retrieval/adapters/haiku_reranker.py` 어댑터 추가 + `bootstrap` 연결만 — 유스케이스는 고치지 않는다)
- [ ] 채택 규칙: **dev MRR@5**가 오르면 채택, 아니면 이전 설정에서 다시 쌓는다. 한 축에서 두 번 연속 안 오르면 그 축은 멈춘다
- [ ] holdout은 제출 후보를 고른 직후에만 본다. 리더보드 제출은 사용자가 하고 점수를 `runs.csv` `lb_*` 칸에 적는다

### Task 7: 정리

- [ ] `README.md`(설치·실행·재현 명령·컨텍스트 맵·사용 모델·설정·Run 기록 표)
- [ ] 최종 `submission.json`이 `Submission.create`를 통과했는지 확인하고 경로 보고
