# SDD ledger — plan: docs/plans/2026-12-01-rag-contest.md

Spec: docs/specs/2026-12-01-rag-contest-design.md

Setup: Ruling: 저장소가 git이 아니고 계획 Global Constraints가 「커밋 단계 없음」 — worktree·task-start/task-done 스크립트(git 커밋 필요)를 쓰지 않고 이 ledger에 손으로 기록, BASE 없음 — 비용: 작업별 diff 범위가 없어 최종 리뷰는 프로젝트 전체 파일을 본다

## Pre-flight (인터페이스 대조)
| 생산 → 소비 | 생산 | 소비 | 결과 |
|---|---|---|---|
| T1 → T4 | `Evidence`, `EvalItem`, `EvidenceJudge.coverage` | BuildDevSet 근거 검증 | 일치 |
| T2 → T3 | `PolicyDocument/Part/Article/Block` | `PassageSegmenter.segment` | 일치 |
| T2 → T4 | `Part`, `Block` | `QuestionWriter.write`, `DevSetSampler.sample` | 일치 |
| T3 → T5 | `Passage`, `part_names()` | `RetrievePassages`, `RiderResolver` | 일치 |
| T1 → T5 | `Submission.create`, `MetricsCalculator` | EvaluateRun/ExportSubmission | 일치 |
| T1 → T5 | (없음) | `RunLog.append(record: RunRecord)` | 충돌: `RunRecord`를 만드는 작업이 없다 |
| T1 → T5 | `EvidenceJudge.coverage`(evaluation) | `Deduplicator`(retrieval)도 겹침 계산 필요 | 충돌: retrieval은 evaluation을 import할 수 없다 |
| T1, T3 | `MAX_PASSAGE_CHARS`(evaluation) | `Passage` 불변식(policy) | 충돌: 같은 대회 규칙 상수를 두 컨텍스트가 씀 |

Pre-flight: Ruling: `RunRecord`는 T5에서 evaluation/domain/model.py에 정의 — 쓰는 곳이 T5뿐 — 비용 없음
Pre-flight: Ruling: bigram 겹침 계산 `bigram_coverage(container, target)`를 공유 커널 `shared/domain/text.py`에 두고 EvidenceJudge·Deduplicator가 함께 씀 — 컨텍스트 경계를 지키면서 채점과 중복 제거가 같은 정규화를 쓰게 — 비용: 공유 커널이 조금 커짐
Pre-flight: Ruling: 대회 규칙 상수(`MAX_PASSAGE_CHARS`, `TOP_K`)는 `shared/domain/contest_rules.py`, 평가 전용(`HIT_THRESHOLD`, `MAX_SUBMISSION_BYTES`)은 evaluation/domain — 두 컨텍스트가 같은 값을 따로 들고 어긋나지 않게 — 비용 없음

## Tasks
Task 1: Ruling: `EvidenceJudge.is_hit`의 threshold를 메서드 인자가 아니라 생성자 필드(`EvidenceJudge(threshold=HIT_THRESHOLD)`)로 — 판정 기준은 판정자의 성질이라 — 비용 없음
Task 1: Ruling: `normalize`는 NFKC 뒤 `str.isalnum()`인 글자만 남김(공식 채점 코드는 비공개라 「공백·문장부호 제거」를 가장 넓게 해석) — 비용: 공식 채점과 기호 처리 차이로 로컬 점수가 조금 다를 수 있음
Task 1: complete (tests: .venv/bin/python -m pytest → 34 passed)
Task 2: Ruling: 특약 수 기대값을 「9개 이상」에서 PDF 북마크의 8개(이름 목록 고정)로 — 슬라이드 수치와 PDF가 다르고 PDF가 근거 자료 — 비용: 9번째 특약이 숨어 있다면 놓침(표지 쪽 훑어봐도 8개)
Task 2: Ruling: `StructureInterpreter.interpret(lines, outline)`로 북마크를 함께 받고 `PdfReader`에 `read_outline` 추가 — 부 경계는 북마크가 가장 믿을 만함 — 비용 없음(포트 메서드 2개, ISP 범위)
Task 2: Ruling: `RawLine`에 `x1`·`page_height` 추가 — 표 칸 구분·꼬리말 띠 판정에 필요 — 비용 없음
Task 2: Ruling: 「제N관」 줄은 조항 경계가 아니라 본문으로 둠 — 작은 조항만 늘어서 — 비용: 관 제목이 앞 조항 끝에 붙음
Task 2: Ruling: 쪽이 바뀌면 블록이 나뉘고 `Article.text`는 블록을 "\n"으로 이음(쪽 끝 단어 중간이 줄바꿈으로 갈릴 수 있음) — 채점은 공백 무시 — 비용: BM25 토큰 몇 개
Task 2: complete (tests: .venv/bin/python -m pytest → 61 passed; artifacts/policy.jsonl 생성, 19개 부)
Task 3: Ruling: 패시지 파일(`artifacts/passages_<policy>.jsonl`)과 패시지 리포지토리를 만들지 않고 실행 때마다 `SegmentPassages`로 계산 — 순수 계산이라 빠르고(수 ms) 저장본이 낡을 위험이 없음, 실행 지문에는 패시지 해시를 넣는다(Task 5) — 비용: 패시지를 파일로 보려면 따로 내보내야 함
Task 3: Ruling: 500자 넘는 문장은 overlap 길이로 잘라 창에 다시 담는다(조각 사이 구분자 없음) — 긴 문장에서도 겹침이 생기게 — 비용 없음
Task 3: Ruling: 합친 패시지의 article_title은 조항 제목을 「 · 」로 이음 — 색인 텍스트에 모든 제목이 들어가게 — 비용 없음
Task 3: complete (tests: .venv/bin/python -m pytest → 77 passed; 실제 PDF 675 패시지, 평균 381자, 150자 미만 31개)
Task 4: Ruling: `QuestionWriter.write(source: SourceBlock, style, mention_rider)` — 계획의 (block, part, …) 대신 조항 제목까지 담은 SourceBlock을 넘김(프롬프트에 조항 제목이 필요) — 비용 없음
Task 4: Ruling: 근거 검증을 「coverage == 1.0」보다 엄격한 「정규화 뒤 연속 부분 문자열 + 10자 이상」으로 — bigram이 흩어져 있어도 1.0이 될 수 있어서 — 비용: 공백·기호만 다른 근거는 통과, 글자가 하나라도 다르면 버림
Task 4: Ruling: `EvalItem.part_name_src`(근거를 뽑은 부) 추가, `BuildDevSet.run`은 `DevSetBuild(dev, holdout, discarded)` 반환 — 분석·검증에 필요 — 비용 없음
Task 4: Ruling: 조립 루트(`bootstrap.py`)·CLI(`entrypoints/cli.py`)·`run.py`를 Task 5에서 Task 4로 당겨 `devset` 명령부터 만듦 — 개발셋을 실제로 만들 입구가 필요 — 비용 없음
Task 4: Ruling: 특약 블록의 절반(짝수 순번)만 특약명을 질문에 넣음(계획대로) — 실제 평가 질문은 특약명을 넣은 비율이 더 높아 보이지만 평가셋 분포에 맞추는 것은 하지 않음 — 비용: 개발셋 분포가 실제와 다를 수 있음
Task 5: Ruling: 특약 모드를 계획의 filter/boost 대신 filter(그 특약만)·prefer(그 특약 먼저, 나머지 뒤)로 — 점수 가산(boost)은 RRF 점수 척도에 묶여 조정 값이 하나 더 생김 — 비용 없음
Task 5: Ruling: 특약이 판별되면 각 색인에서 전체 패시지를 받아 거른 뒤 cand개로 자름 — 특약 패시지가 상위 cand 밖에 있을 수 있어서 — 비용: 그 질문만 검색량 증가(675개, 무시할 수준)
Task 5: Ruling: 재순위기 입력은 `index_text`(부·조항 제목 + 원문) — 특약 맥락을 재순위기가 보게 — 비용 없음(실험으로 바꿀 수 있음)
Task 5: Ruling: `dedup_threshold=None`이면 중복 제거 끔(베이스라인 재현용), 쪽 단위 분할 `SegmentationPolicy(mode="page")` 추가(베이스라인 눈금 맞추기용) — 비용 없음
Task 5: Ruling: `submit_check.html`(베이스라인의 점검 페이지)은 만들지 않음 — 문항별 예측은 `runs/<id>/*_preds.jsonl`로 남음 — 비용: 눈으로 훑을 화면 없음
Task 4: complete (tests: .venv/bin/python -m pytest → 130 passed, 2 skipped; dev 185 · holdout 97 · 버림 18, Haiku 299회 $0.049)
Task 5: complete (tests: .venv/bin/python -m pytest → 130 passed, 2 skipped; RAG_MODEL_TESTS=1 → 2 passed; 눈금: baseline dev MRR@5 0.6940 vs 리더보드 0.5321)
Task 6: Ruling: 특약 라우팅은 차이 없음(0.9502)이라 채택 규칙대로 넣지 않음 — 대회 규칙(특약 지정)과 맞는 장치지만 재순위기가 이미 지정 특약을 1위로 올림(엄격 지표로 확인) — 비용: 리더보드에서만 드러나는 특약 혼동이 있으면 놓침
Task 6: Ruling: 「주계약」 언급 라우팅을 기본 끔, `route_main`을 프리셋 키로 — d106 오라우팅 — 비용 없음
Task 6: Ruling: 엄격(특약 지정) 지표 추가 — `EvaluateRun`은 `Passage` 예측을 받는다(평가 컨텍스트가 policy의 공표된 언어 `Passage`를 앎), `runs.csv` 헤더 변경 → 백업 후 마이그레이션 — 비용: 옛 행은 엄격 지표가 빈 칸
Task 6: Ruling: Haiku 2단계 재순위는 `TwoStageReranker`(Reranker 포트를 구현하는 조합, application 계층) + `HaikuReranker` 어댑터로 — 유스케이스 무수정(OCP) — 비용 없음
Task 6: Ruling: 후보 B(haiku8)는 홀드아웃만 재고 대회 질문 250개는 API로 보내지 않음 — 규칙 「평가셋을 외부에 공유하기 금지」 해석은 사용자 몫(되돌릴 수 없는 외부 전송) — 비용: 더 높은 후보의 리더보드 점수를 아직 모름
Task 6: complete (tests: .venv/bin/python -m pytest → 144 passed, 2 skipped; dev 채택 0.9673(haiku8), 홀드아웃 A 0.8952 · B 0.9622)
Task 7: Ruling: 리더보드 점수는 `runs.csv`를 고치지 않고 `leaderboard.csv`에 덧붙임(`lb` 명령), `report` 명령이 합쳐 Run 기록 표를 만듦, `runs.csv`의 빈 `lb_*` 열은 백업 후 삭제 — 계획의 「runs.csv lb_* 칸에 적는다」는 덧붙이기만 규칙과 충돌 — 비용 없음
Task 7: complete (tests: .venv/bin/python -m pytest → 144 passed, 2 skipped; README·requirements 갱신, 루트 submission.json = 후보 A, 형식 검사 통과)
Final review: fresh reviewer (model fable) — Critical 0 · Important 4 · Minor 다수. 후보 A 제출 파일은 실측으로 유효 판정
Final: Ruling: Declined-to-judge 9줄 — 대회 질문 외부 전송 해석(사용자 몫으로 둠, 코드로 막는 장치는 Important 2로 추가) · 공식 채점 기호 처리(비공개, `|` 민감도는 리뷰어가 재서 MRR 불변) · 단가 정확성(결과 무관) · 슬라이드 예시 사용(공개 자료, 라벨링 아님) · 모델 재현(금지 범위) · 모델 테스트(이 세션에서 통과) · html·패시지 파일(앞선 Ruling) · `.env` 권한(범위 밖) · 150자 미만 불리(제출 1위에 없음) — 모두 그대로 둔다 — 비용: 공식 채점의 기호 처리가 다르면 표 행의 ` | `가 영향을 줄 수 있음
Final: minor (deferred): 표 칸 구분자 ` | `가 원문에 없는 글자(제출 context 360개) — 공식 채점이 기호를 지우면 영향 없음(리뷰어 재채점 불변)
Final: minor (deferred): 칸 안 줄바꿈 표(179쪽 지급기준표)가 y좌표 기준으로 행끼리 섞임 — `find_tables()` 검토
Final: minor (deferred): 별첨1 「7.」 소제목 미인식
Final: minor (deferred): 중복 제거가 양방향 최댓값이라 짧은 앞 패시지가 그것을 품은 긴 뒤 패시지를 뺌
Final: minor (deferred): BM25 점수 0인 문서도 k개를 채워 RRF 가산
Final: minor (deferred): RiderResolver 대소문자·판 표시 뗀 키 충돌 시 사전순 선택, 대회 질문 「특약」 68개 중 13개 미판별(현재 프리셋은 라우팅 끔)
Final: minor (deferred): `Submission.create({}, [])` 성공, 3MB 검사가 `to_json`에 있음
Final: minor (deferred): 홀드아웃 근거 97개 중 8개가 dev 근거와 같은 글자(특약 간 동일 문구)
Final: minor (deferred): `MIN_EVIDENCE_CHARS`·근거 검증이 application에, 프롬프트 문구 `QUESTION_STYLES`가 domain에
Final: minor (deferred): 거절·잘림 응답을 캐시(영구 실패), `anthropic.APIError`만 잡음, APIError 경로 마스킹 테스트 없음
Final: minor (deferred): 의존성 검사기 구멍 — `importlib`·`__import__`, 둘째 칸 `adapters` 아무 곳, domain 표준 라이브러리 I/O, 프랙탈 모양 자체
Final: minor (deferred): `docs/glossary.md` 컨텍스트 맵이 「{id: [패시지 원문]}」로 남음(지금은 Passage), Article 식별자 유일성 미강제
Final: fixed Important 1 (Haiku 실패가 묻힘) — `RunRecord.llm_calls/llm_failures`·`runs.csv` 열 추가(백업 runs.csv.bak-20261201-llmcols), 실패가 있으면 `--submit` 거부(exit 1)·LLM 보고 출력 — test_llm_failures_are_recorded_and_block_submission · test_csv_run_log_records_llm_counts RED→GREEN(코드를 빼고 실패 확인), suite 156/156 (+2 skipped)
Final: fixed Important 2 (대회 질문 외부 전송 안전장치) — LLM 프리셋의 `--submit`은 `--allow-external-llm` 없으면 아무 포트도 부르기 전에 멈춤(exit 2) — test_submit_with_external_llm_preset_requires_explicit_flag RED→GREEN, suite 156/156
Final: fixed Important 3 (지문 누락) — `run_inputs`: 코드 트리·PDF·템플릿 sha, 장치·정밀도, SegmentationPolicy·RetrievalConfig 전체(기본값 포함), LLM 모델·effort를 config.json·run_id 지문에 넣음, `prepare`는 매번 PDF를 다시 해석 — test_run_inputs_* · test_run_id_changes_when_any_input_changes · tests/shared/adapters/test_runtime.py RED(ImportError)→GREEN, suite 156/156
Final: fixed Important 4 (조립 루트가 앱 일을 함) — `StartRun`·`LoadEvalSet`·`LoadContestQuestions` 유스케이스(인바운드 포트), `PreparedRun`으로 호출 순서 결합 제거, 프리셋은 `presets.py`로 — tests/evaluation/application/test_start_run.py RED(ImportError)→GREEN, suite 156/156
Final: Ruling: `App.llm_usage()`·`llm_report()`는 포트가 아니라 조립 루트의 진단 메서드로 남김 — 어댑터(CachedHaiku) 상태를 읽는 일이라 유스케이스가 할 일이 없다 — 비용: CLI가 포트 아닌 메서드 두 개를 부른다
Final: 재현 확인 — 수정 뒤 후보 A를 다시 만들어(run 1201-132526-dedup-32a355) 이전 제출 파일·루트 submission.json과 바이트 동일
Final: Ruling: git이 없어 finishing-a-development-branch(병합·PR)는 해당 없음, ledger는 지우지 않고 docs/plans/로 옮김 — git 기록이 없으니 이 파일이 결정의 유일한 기록 — 비용 없음
