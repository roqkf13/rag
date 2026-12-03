"""분석 전용: D(cells-expand500) 파이프라인의 교차 인코더 점수·Haiku 순위를 문항마다 기록한다(Haiku는 캐시)."""
import json, sys, time
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import RankFusion

OUT = "artifacts/analysis/2026-12-02/trace.jsonl"
app = App()
prepared = app.prepare("cells-expand500")
r = prepared.retriever
first, second, top_m = r._reranker._first, r._reranker._second, r._reranker._top_m
cfg = r._config
with open(OUT, "w", encoding="utf-8") as out:
    for split in ("dev_multi", "holdout_multi", "holdout2_multi"):
        for item in app.load_eval_set().run(split):
            query = Query(item.question, r._resolver.resolve(item.question))
            fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
            pool = [r._passages[c.passage_idx] for c in fused]
            ce = first.rerank(query, [p.index_text for p in pool])
            order = sorted(range(len(pool)), key=lambda i: -ce[i])
            top = order[:top_m]
            hk = second.rerank(query, [pool[i].index_text for i in top])
            haiku_top = [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])]
            out.write(json.dumps({"split": split, "id": item.id, "pool": [p.id for p in pool], "ce": ce,
                                  "haiku_top": haiku_top}, ensure_ascii=False) + "\n")
print(app.llm_report())
