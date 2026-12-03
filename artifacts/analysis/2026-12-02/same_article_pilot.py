"""분석 전용: Haiku 1위와 같은 조항의 후보가 상위 8개에 더 있으면 그중 교차 인코더 최고점을 1위로(1단계·작은 범위).
사용: same_article_pilot.py pilot — 놓친 17 + 맞힌 표본 40 / full — 287 전부
"""
import json, sys, random, collections
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion

S = "artifacts/analysis/2026-12-02/"
MODE = sys.argv[1]
attr = json.load(open(S + "stage_attr.json"))
kinds = {(x["split"], x["id"]): x["kind"][0] for x in json.load(open(S + "miss_detail.json"))}
miss = [(x["split"], x["id"]) for x in attr if x["stage"] != "정답"]
ok = [(x["split"], x["id"]) for x in attr if x["stage"] == "정답"]
targets = miss + random.Random(0).sample(ok, 40) if MODE == "pilot" else miss + ok
app = App()
r = app.prepare("cells-expand500").retriever
first, second, top_m, cfg = r._reranker._first, r._reranker._second, r._reranker._top_m, r._config
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)
items = {(s, it.id): it for s in ("dev_long", "dev_long2") for it in app.load_eval_set().run(s)}
article = lambda p: (p.part_name, p.article_title)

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
    haiku_top = [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])]
    pick = haiku_top[0]
    siblings = [i for i in top if article(pool[i]) == article(pool[pick])]
    best = max(siblings, key=lambda i: ce[i])
    new_top = [best] + [i for i in haiku_top if i != best]
    hit = lambda i: judge.is_hit(expander.expand(pool[i]).text, item.evidences)
    def first_hit(idx_order):
        ranked = [pool[i] for i in idx_order + rest]
        kept = [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
        return next((k for k, p in enumerate(kept, 1) if judge.is_hit(expander.expand(p).text, item.evidences)), None)
    rows.append({"key": key, "kind": kinds.get(key, "-"), "n_siblings": len(siblings), "changed": best != pick,
                 "ceiling": any(hit(i) for i in siblings), "d": first_hit(haiku_top), "v": first_hit(new_top)})
json.dump(rows, open(S + f"same_article_{MODE}.json", "w"), ensure_ascii=False)

a = [x for x in rows if x["kind"] == "A"]
print(f"[상한] 같은 조항 {len(a)}문항 중 상위 8개 안에 같은 조항의 정답 패시지가 있는 문항: {sum(1 for x in a if x['ceiling'])}")
mm = [x for x in rows if x["key"] in set(miss)]
oo = [x for x in rows if x["key"] not in set(miss)]
print(f"[방법] 놓친 {len(mm)}문항 중 1위 정답이 된 문항: {sum(1 for x in mm if x['v'] == 1)} (유형별 {dict(collections.Counter(x['kind'] for x in mm if x['v'] == 1))})")
print(f"[방법] 맞힌 {len(oo)}문항 중 1위를 바꾼 문항 {sum(1 for x in oo if x['changed'])} · 1위를 잃은 문항 {sum(1 for x in oo if x['v'] != 1)}")
mrr = lambda k: sum(1 / x[k] for x in rows if x[k]) / len(rows)
print(f"이 {len(rows)}문항 MRR@5: 지금 {mrr('d'):.4f} → 규칙 적용 {mrr('v'):.4f} · Hit@1 {sum(1 for x in rows if x['d'] == 1)} → {sum(1 for x in rows if x['v'] == 1)}")
