"""분석 전용(1단계): 실제 대회 질문 모양(일상어·약관 문구 적게·두 가지 묻기 1/3)으로 평가 문항 30개를 만든다."""
import sys, statistics
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.application.use_cases import _evidence_in_source, _names_part
from policy_rag.evaluation.domain.model import QUESTION_STYLES, EvalItem, Evidence
from policy_rag.evaluation.domain.services import DevSetSampler, assign_style, part_bodies, GENERAL_STYLES, RIDER_STYLE
from policy_rag.policy.domain.model import BlockKind, PartKind
from policy_rag.evaluation.adapters.haiku_question_writer import SCHEMA, MAX_TOKENS
from policy_rag.shared.domain.text import normalize

SYSTEM_PLAIN = """# 역할
너는 보험 약관 검색 시스템을 평가할 질문을 만드는 출제자다. 질문은 약관을 읽어 본 적 없는 가입자가 상담 창구에서 묻는 말처럼 쓴다.

# 작업
주어진 약관 발췌문 안의 구절로 답할 수 있는 질문 하나와, 그 답의 근거 구절을 만든다.

# 규칙
1. 근거(evidence)는 발췌문에서 연속된 구절을 한 글자도 바꾸지 말고 그대로 복사한다. 길이는 요청을 따른다.
2. 질문은 근거를 읽어야만 답할 수 있을 만큼 구체적으로 쓴다. 근거가 여러 곳에 흔히 있는 일반 문구(「이 특약에 정하지 않은 사항은…」)는 고르지 않는다.
3. 질문에 약관의 표현을 옮기지 않는다. 발췌문에 있는 네 글자 이상 이어진 표현을 그대로 쓰지 말고, 약관 용어는 일상어로 바꾼다
   (예: 보험수익자 → 보험금 받을 사람, 납입최고 → 보험료 독촉, 계약의 부활 → 끊긴 보험 되살리기, 피보험자 → 보험 대상자, 해지환급금 → 해지하면 돌려받는 돈).
4. 질문은 50자 안팎의 한 문장 한국어 질문으로 쓴다. 답(숫자·기간·금액 등)을 질문에 미리 넣지 않는다.
5. 요청에 특약 이름을 넣으라고 하면 질문에 그 특약 이름을 그대로 넣는다(뒤의 괄호 「(무배당, 갱신형)」은 빼도 된다). 넣지 말라고 하면 어떤 특약 이름도 쓰지 않는다.
6. 발췌문이 목차·제목뿐이라 물을 거리가 없으면 question과 evidence를 빈 문자열로 둔다.

# 출력
evidence(근거 원문 복사)를 먼저 정하고, 그 근거로 답하는 question을 쓴다."""
ONE = "한 가지만 묻는다. 근거는 30~200자, 한두 문장(표라면 한두 행)."
TWO = "근거 안의 두 가지(예: 정의와 조건, 기간과 금액)를 한 문장으로 함께 묻는다. 근거는 연속된 2~3문장, 120~400자(표라면 두세 행)."
MAX_LITERAL = 0.30

def user_message(source, style, mention_rider, two):
    rider_rule = f"질문에 특약 이름 「{source.part.name}」을 넣는다." if mention_rider else "질문에 특약 이름을 넣지 않는다."
    return ("# 약관 발췌\n" f"부: {source.part.name}\n" f"조항: {source.article.title or '(제목 없음)'}\n" f"쪽: {source.block.page}\n\n"
            f"{source.block.text}\n\n" "# 요청\n" f"질문 유형: {style} — {QUESTION_STYLES[style]}\n"
            f"질문 형태: {TWO if two else ONE}\n" f"특약 이름: {rider_rule}")

app = App()
doc = app._policy_repository.load()
body = normalize("\n".join(part_bodies(doc).values()))
grams = {body[i:i + 4] for i in range(len(body) - 3)}
def literal(q):
    n = normalize(q); g = [n[i:i + 4] for i in range(len(n) - 3)]
    return sum(x in grams for x in g) / len(g) if g else 1.0

existing = [e.text for s in ("dev", "holdout", "holdout2", "dev_long", "dev_long2") for it in app.load_eval_set().run(s) for e in it.evidences]
sources = DevSetSampler().sample(doc, 30, seed=21, min_block_chars=150, exclude_evidence=existing)
llm = app._haiku()
items, dropped = [], {"생성 실패·근거 불일치": 0, "문구 비율 초과": 0}
rider_seen = 0
for index, source in enumerate(sources):
    style, mention = assign_style(source, index)
    if source.part.kind is PartKind.RIDER:
        rider_seen += 1
        mention = rider_seen % 5 in (1, 2, 3)  # 특약 블록(표 포함) 5개 중 3개에 특약 이름(전체 약 27% 목표)
        if source.block.kind is not BlockKind.TABLE:
            style = RIDER_STYLE if mention else GENERAL_STYLES[rider_seen % len(GENERAL_STYLES)]
    two = index % 3 == 2
    reply = llm.complete_json(SYSTEM_PLAIN, user_message(source, style, mention, two), SCHEMA, MAX_TOKENS)
    q, ev = (str(reply.get("question", "")).strip(), str(reply.get("evidence", "")).strip()) if reply else ("", "")
    if not q or not ev or not _evidence_in_source(ev, source):
        dropped["생성 실패·근거 불일치"] += 1; continue
    short_name = source.part.name.split("(")[0]
    if literal(q.replace(source.part.name, "").replace(short_name, "")) > MAX_LITERAL:  # 특약 이름은 문구 비율에서 뺀다
        dropped["문구 비율 초과"] += 1; continue
    named = source.part.name if mention and _names_part(q, source.part.name) else None
    items.append(EvalItem(id=f"plain_pilot-{len(items) + 1:03d}", question=q, evidences=(Evidence(ev),), part=named,
                          style=style if not two else "복합 질문", src_page=source.block.page, part_name_src=source.part.name))
app._eval_sets.save("plain_pilot", items)
contest = list(app.load_contest_questions().run().values())
qs = [it.question for it in items]
print(f"표집 {len(sources)} · 만든 문항 {len(items)} · 버림 {dropped}")
for name, xs in (("대회 질문", contest), ("plain_pilot", qs)):
    print(f"{name:10} 길이 중앙값 {statistics.median(len(q) for q in xs):4.0f} · 문구 비율 평균 {statistics.mean(literal(q) for q in xs):.2f} · "
          f"「특약」 언급 {sum('특약' in q for q in xs) / len(xs):.2f}")
print("근거 길이 중앙값", statistics.median(len(it.evidences[0].text) for it in items))
print("LLM:", {k: llm.stats[k] for k in ("api_calls", "cache_hits", "failures") if k in llm.stats})
for it in items[:8]:
    print(" -", it.question)
