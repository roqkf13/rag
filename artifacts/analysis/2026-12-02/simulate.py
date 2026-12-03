"""분석 전용: trace.jsonl로 교차 인코더·Haiku 순위 합치기 방식을 시뮬레이션(운영 코드의 중복 제거·넓히기·채점 그대로)."""
import json, sys
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.model import SegmentationPolicy
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.presets import PRESETS
from policy_rag.retrieval.domain.services import Deduplicator

S = "artifacts/analysis/2026-12-02/"
cfg = PRESETS["cells-expand500"]
app = App()
doc = app.interpret_policy(cfg["table_mode"], cfg["numbered_heading_max_x0"]).run(app.pdf_path)
passages = {p.id: p for p in app.segment_passages().run(SegmentationPolicy(**cfg["segmentation"]))}
items = {(s, it.id): it for s in ("dev_multi", "holdout_multi", "holdout2_multi") for it in app.load_eval_set().run(s)}
trace = [json.loads(l) for l in open(S + "trace.jsonl", encoding="utf-8")]
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)

def ce_order(t): return sorted(range(len(t["pool"])), key=lambda i: -t["ce"][i])
def s0(t):
    o = ce_order(t); top = t["haiku_top"]
    return top + [i for i in o if i not in top]
def first_hit(t, order):
    pool = [passages[t["pool"][i]] for i in order]
    kept = [pool[i] for i in dedup.keep([p.text for p in pool])][:5]
    item = items[(t["split"], t["id"])]
    for rank, p in enumerate(kept, 1):
        if judge.is_hit(expander.expand(p).text, item.evidences): return rank
    return None
def metrics(strategy, splits):
    ranks = [first_hit(t, strategy(t)) for t in trace if t["split"] in splits]
    n = len(ranks)
    return sum(1/r for r in ranks if r)/n, sum(1 for r in ranks if r == 1)/n
