"""분석 전용: D가 1위를 놓친 17문항에서 Haiku가 고른 1위가 정답과 어떤 관계인지 본다(캐시만)."""
import json, sys, collections
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion
from policy_rag.shared.domain.text import bigram_coverage

S = "artifacts/analysis/2026-12-02/"
misses = {(x["split"], x["id"]) for x in json.load(open(S + "stage_attr.json")) if x["stage"] != "정답"}
app = App()
r = app.prepare("cells-expand500").retriever
first, second, top_m, cfg = r._reranker._first, r._reranker._second, r._reranker._top_m, r._config
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)
items = {(s, it.id): it for s in ("dev_long", "dev_long2") for it in app.load_eval_set().run(s)}
cov = lambda text, item: max(bigram_coverage(text, e.text) for e in item.evidences)
out = []
for key in sorted(misses):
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
    pick = kept[0]
    gold = [p for p in pool if judge.is_hit(expander.expand(p).text, item.evidences)]
    gold_titles = {(p.part_name, p.article_title) for p in gold}
    same_article = (pick.part_name, pick.article_title) in gold_titles
    same_part = pick.part_name in {p.part_name for p in gold}
    c_exp, c_raw = cov(expander.expand(pick).text, item), cov(pick.text, item)
    if same_article:
        kind = "A 같은 조항(창이 근거를 다 못 담음)"
    elif same_part:
        kind = "B 같은 부의 다른 조항"
    elif c_exp >= 0.5:
        kind = "C 다른 부의 비슷한 조항(근거 절반 이상 겹침)"
    else:
        kind = "D 엉뚱한 곳"
    first_hit = next((k for k, p in enumerate(kept, 1) if judge.is_hit(expander.expand(p).text, item.evidences)), None)
    out.append({"split": key[0], "id": key[1], "kind": kind, "first_hit": first_hit, "cov_pick_expanded": round(c_exp, 2),
                "cov_pick_raw": round(c_raw, 2), "pick": f"{pick.part_name} / {pick.article_title}",
                "gold": sorted(f"{a} / {b}" for a, b in gold_titles)[:2], "style": item.style,
                "question": item.question, "evidence": item.evidences[0].text[:120]})
json.dump(out, open(S + "miss_detail.json", "w"), ensure_ascii=False, indent=1)
for k, v in sorted(collections.Counter(x["kind"] for x in out).items()):
    print(f"{v:2}  {k}")
print()
for x in out:
    print(f"{x['id']:6} {x['kind'][0]} 정답순위 {x['first_hit']} · 고른 것 담은 비율 {x['cov_pick_expanded']:.2f}(창 전 {x['cov_pick_raw']:.2f}) · {x['pick'][:40]}")
