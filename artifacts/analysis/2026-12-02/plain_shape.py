"""2단계 모양 확인: 대회 질문 대 plain(+ plain_pilot) — 1단계와 같은 기준."""
import sys, statistics, json
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import LiteralnessMeter
app = App()
doc = app.interpret_policy("cells").run(app.pdf_path)
meter = LiteralnessMeter(doc)
contest = list(app.load_contest_questions().run().values())
plain = app.load_eval_set().run("plain")
both = plain + app.load_eval_set().run("plain_pilot")
for name, qs in (("대회 질문", contest), ("plain", [i.question for i in plain]), ("plain+pilot", [i.question for i in both])):
    print(f"{name:11} n={len(qs):3} · 길이 중앙값 {statistics.median(len(q) for q in qs):3.0f} · 문구 비율 평균 {statistics.mean(meter.ratio(q) for q in qs):.2f} · "
          f"「특약」 언급 {sum('특약' in q for q in qs) / len(qs):.2f}")
print("유형:", {s: sum(1 for i in plain if i.style == s) for s in sorted({i.style for i in plain})})
print("근거 길이 중앙값:", statistics.median(len(i.evidences[0].text) for i in plain))
