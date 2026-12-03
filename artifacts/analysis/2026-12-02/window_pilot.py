"""분석 전용: Haiku가 고른 패시지를 품는 500자 창 중 교차 인코더 점수가 가장 높은 창을 내면 어떻게 되나(1단계·작은 범위).
사용: window_pilot.py pilot   — 놓친 17문항 + 맞힌 문항 표본 40개
      window_pilot.py full    — 긴 근거셋 287문항 전부
"""
import json, sys, random, collections
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion
from policy_rag.shared.domain.text import bigram_coverage

S = "artifacts/analysis/2026-12-02/"
MODE, W, STEP = sys.argv[1], 500, 20
attr = json.load(open(S + "stage_attr.json"))
kinds = {(x["split"], x["id"]): x["kind"][0] for x in json.load(open(S + "miss_detail.json"))}
miss = [(x["split"], x["id"]) for x in attr if x["stage"] != "정답"]
ok = [(x["split"], x["id"]) for x in attr if x["stage"] == "정답"]
targets = miss + random.Random(0).sample(ok, 40) if MODE == "pilot" else miss + ok
app = App()
r = app.prepare("cells-expand500").retriever
first, second, top_m, cfg = r._reranker._first, r._reranker._second, r._reranker._top_m, r._config
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, W)
bodies = expander._part_texts
items = {(s, it.id): it for s in ("dev_long", "dev_long2") for it in app.load_eval_set().run(s)}
cov = lambda text, item: max(bigram_coverage(text, e.text) for e in item.evidences)

def windows(p):
    body = bodies.get(p.part_name, "")
    start = body.find(p.text)
    if start < 0 or len(p.text) >= W:
        return [expander.expand(p).text]
    end = start + len(p.text)
    lo, hi = max(0, end - W), min(start, max(0, len(body) - W))
    starts = sorted(set(list(range(lo, hi + 1, STEP)) + [hi]))
    return [body[s : s + W] for s in starts]

def best_window(query, p):
    ws = windows(p)
    if len(ws) == 1:
        return ws[0]
    scores = first.rerank(query, [f"{p.part_name} {p.article_title}\n{w}" for w in ws])
    centered = expander.expand(p).text
    return max(range(len(ws)), key=lambda i: (scores[i], -abs(ws.index(ws[i]) - len(ws) // 2))) and ws[max(range(len(ws)), key=lambda i: scores[i])] or ws[0]

rows = []
for key in targets:
    item = items[key]
    query = Query(item.question, r._resolver.resolve(item.question))
    fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
    pool = [r._passages[c.passage_idx] for c in fused]
    ce = first.rerank(query, [p.index_text for p in pool])
    order = sorted(range(len(pool)), key=lambda i: -ce[i])
    top, rest = order[:top_m], order[top_m:]
    hk = second.rerank(query, [pool[i].index_text for i in top])
    ranked = [pool[i] for i in [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])] + rest]
    kept = [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
    d_texts = [expander.expand(p).text for p in kept]
    v_texts = [best_window(query, p) for p in kept]
    ceiling = max(cov(w, item) for w in windows(kept[0]))
    fh = lambda texts: next((k for k, t in enumerate(texts, 1) if judge.is_hit(t, item.evidences)), None)
    rows.append({"key": key, "kind": kinds.get(key, "-"), "d": fh(d_texts), "v": fh(v_texts),
                 "ceiling_top1": round(ceiling, 2), "d_cov1": round(cov(d_texts[0], item), 2), "v_cov1": round(cov(v_texts[0], item), 2)})
json.dump(rows, open(S + f"window_{MODE}.json", "w"), ensure_ascii=False)

a = [x for x in rows if x["kind"] == "A"]
print(f"[상한] A 유형 {len(a)}문항 중 창을 옮겨 0.70을 넘길 수 있는 문항: {sum(1 for x in a if x['ceiling_top1'] >= 0.7)}  "
      f"({', '.join(f'{x['key'][1]} {x['ceiling_top1']}' for x in a)})")
mm = [x for x in rows if x["key"] in set(miss)]
oo = [x for x in rows if x["key"] not in set(miss)]
print(f"[방법] 놓친 {len(mm)}문항 중 1위 정답이 된 문항: {sum(1 for x in mm if x['v'] == 1)}  "
      f"(유형별 {dict(collections.Counter(x['kind'] for x in mm if x['v'] == 1))})")
print(f"[방법] 맞힌 {len(oo)}문항 중 1위를 잃은 문항: {sum(1 for x in oo if x['v'] != 1)}  · 5위 안에서도 잃은 문항: {sum(1 for x in oo if x['v'] is None)}")
mrr = lambda k: sum(1 / x[k] for x in rows if x[k]) / len(rows)
print(f"이 {len(rows)}문항 MRR@5: 지금 {mrr('d'):.4f} → 창 옮기기 {mrr('v'):.4f} · Hit@1 {sum(1 for x in rows if x['d'] == 1)} → {sum(1 for x in rows if x['v'] == 1)}")
