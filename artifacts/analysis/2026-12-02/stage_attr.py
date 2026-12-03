"""분석 전용: D가 1위를 놓친 문항을 단계별(분할·후보·교차 인코더·판정)로 나눈다(Haiku는 캐시만)."""
import json, sys, collections
sys.path.insert(0, ".")
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion
from policy_rag.shared.domain.text import bigram_coverage

S = "artifacts/analysis/2026-12-02/"
app = App()
prepared = app.prepare("cells-expand500")
r = prepared.retriever
first, second, top_m, cfg = r._reranker._first, r._reranker._second, r._reranker._top_m, r._config
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)
all_passages = r._passages
expanded_all = {p.id: expander.expand(p).text for p in all_passages}
out = []
for split in ("dev_long", "dev_long2"):
    for item in app.load_eval_set().run(split):
        query = Query(item.question, r._resolver.resolve(item.question))
        hits_all = [p.id for p in all_passages if judge.is_hit(expanded_all[p.id], item.evidences)]
        fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
        pool = [r._passages[c.passage_idx] for c in fused]
        ce = first.rerank(query, [p.index_text for p in pool])
        order = sorted(range(len(pool)), key=lambda i: -ce[i])
        top, rest = order[:top_m], order[top_m:]
        hk = second.rerank(query, [pool[i].index_text for i in top])
        final_order = [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])] + rest
        ranked = [pool[i] for i in final_order]
        kept = [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
        first_hit = next((k for k, p in enumerate(kept, 1) if p.id in hits_all), None)
        in_pool = [k for k, p in enumerate(pool) if p.id in hits_all]
        ce_rank = min((order.index(k) + 1 for k in in_pool), default=None)
        best_cov = max(bigram_coverage(t, e.text) for t in expanded_all.values() for e in item.evidences)
        if first_hit == 1:
            stage = "정답"
        elif not hits_all:
            stage = "① 분할: 근거를 70% 이상 담은 패시지가 없음"
        elif not in_pool:
            stage = "② 후보 모으기: 정답 패시지가 후보 30개 밖"
        elif ce_rank > top_m:
            stage = "③ 교차 인코더: 정답이 상위 8개 밖"
        else:
            stage = "④ 판정: 상위 8개 안에 있는데 못 고름"
        out.append({"split": split, "id": item.id, "stage": stage, "first_hit": first_hit, "ce_rank": ce_rank,
                    "n_hit_passages": len(hits_all), "best_cov": round(best_cov, 2), "question": item.question})
json.dump(out, open(S + "stage_attr.json", "w"), ensure_ascii=False)
c = collections.Counter(x["stage"] for x in out)
print(f"287문항 중 1위 정답 {c['정답']} · 놓침 {len(out) - c['정답']}")
for k, v in c.most_common():
    if k != "정답": print(f"  {v:2}  {k}")
