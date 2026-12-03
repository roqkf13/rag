"""분석 전용: Haiku 판정이 같은 입력에서 얼마나 흔들리는지(표본 0 = 캐시, 표본 1 = 새로 묻기)."""
import json, sys
sys.path.insert(0, ".")
from pathlib import Path
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.adapters.haiku_reranker import HaikuReranker
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion
from policy_rag.shared.adapters.llm_cache import CachedHaiku
from policy_rag.shared.adapters.settings import load_api_key

OUT = "artifacts/analysis/2026-12-02/stability.jsonl"
app = App()
prepared = app.prepare("cells-expand500")
r = prepared.retriever
first, second, top_m, cfg = r._reranker._first, r._reranker._second, r._reranker._top_m, r._config
resample_llm = CachedHaiku(Path("artifacts/llm_cache"), api_key=load_api_key(Path(".env")), sample=1)
second_s1 = HaikuReranker(resample_llm)
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)

def final_first_hit(pool, order, item):
    ranked = [pool[i] for i in order]
    kept = [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
    if item is None:
        return None, kept[0].id
    for rank, p in enumerate(kept, 1):
        if judge.is_hit(expander.expand(p).text, item.evidences):
            return rank, kept[0].id
    return None, kept[0].id

questions = [(s, it.id, it.question, it) for s in ("dev_multi", "holdout_multi", "holdout2_multi", "dev_long")
             for it in app.load_eval_set().run(s)]
questions += [("contest", qid, q, None) for qid, q in app.load_contest_questions().run().items()]
with open(OUT, "w", encoding="utf-8") as out:
    for split, qid, text, item in questions:
        query = Query(text, r._resolver.resolve(text))
        fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
        pool = [r._passages[c.passage_idx] for c in fused]
        ce = first.rerank(query, [p.index_text for p in pool])
        order = sorted(range(len(pool)), key=lambda i: -ce[i])
        top, rest = order[:top_m], order[top_m:]
        result = {"split": split, "id": qid}
        for name, judge_model in (("s0", second), ("s1", second_s1)):
            hk = judge_model.rerank(query, [pool[i].index_text for i in top])
            reordered = [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])]
            rank, first_id = final_first_hit(pool, reordered + rest, item)
            result[name] = {"first_hit": rank, "top1": first_id}
        out.write(json.dumps(result, ensure_ascii=False) + "\n")
print(app.llm_report())
print("표본1:", resample_llm.stats)
