"""분석 전용: 같은 조항 규칙을 새 데이터(다른 Haiku 표본·다른 평가셋)로 짝 비교 재판정 + 대회 질문의 1위 변경 수."""
import json, sys, math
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

S = "artifacts/analysis/2026-12-02/"
TASKS = {"dev_long": [1], "dev_multi": [0, 1], "holdout_multi": [0, 1], "holdout2_multi": [0, 1], "contest": [0, 1]}
app = App()
r = app.prepare("cells-expand500").retriever
first, top_m, cfg = r._reranker._first, r._reranker._top_m, r._config
key = load_api_key(Path(".env"))
llms = {s: CachedHaiku(Path("artifacts/llm_cache"), api_key=key, sample=s) for s in (0, 1)}
haiku = {s: HaikuReranker(llm) for s, llm in llms.items()}
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)
article = lambda p: (p.part_name, p.article_title)
out = []
for split, samples in TASKS.items():
    if split == "contest":
        qs = [(qid, q, None) for qid, q in app.load_contest_questions().run().items()]
    else:
        qs = [(it.id, it.question, it) for it in app.load_eval_set().run(split)]
    for qid, question, item in qs:
        query = Query(question, r._resolver.resolve(question))
        fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
        pool = [r._passages[c.passage_idx] for c in fused]
        ce = first.rerank(query, [p.index_text for p in pool])
        order = sorted(range(len(pool)), key=lambda i: -ce[i])
        top, rest = order[:top_m], order[top_m:]
        for s in samples:
            hk = haiku[s].rerank(query, [pool[i].index_text for i in top])
            haiku_top = [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])]
            pick = haiku_top[0]
            best = max([i for i in top if article(pool[i]) == article(pool[pick])], key=lambda i: ce[i])
            new_top = [best] + [i for i in haiku_top if i != best]
            def finish(idx_order):
                ranked = [pool[i] for i in idx_order + rest]
                return [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
            d_kept, v_kept = finish(haiku_top), finish(new_top)
            row = {"split": split, "id": qid, "sample": s, "changed": d_kept[0].id != v_kept[0].id,
                   "d_top1": d_kept[0].id, "v_top1": v_kept[0].id}
            if item is not None:
                fh = lambda kept: next((k for k, p in enumerate(kept, 1) if judge.is_hit(expander.expand(p).text, item.evidences)), None)
                row["d"], row["v"] = fh(d_kept), fh(v_kept)
            out.append(row)
json.dump(out, open(S + "same_article_rejudge.json", "w"), ensure_ascii=False)

def sign_p(g, l):  # 한쪽 부호 검정: 효과가 없을 때 얻음이 g개 이상 나올 확률
    n = g + l
    return sum(math.comb(n, k) for k in range(g, n + 1)) / 2 ** n if n else 1.0
G = L = 0
print(f"{'나눔':15} 표본  문항  바뀜  얻음  잃음")
for split, samples in TASKS.items():
    if split == "contest":
        continue
    for s in samples:
        xs = [x for x in out if x["split"] == split and x["sample"] == s]
        g = sum(1 for x in xs if x["v"] == 1 and x["d"] != 1); l = sum(1 for x in xs if x["d"] == 1 and x["v"] != 1)
        G += g; L += l
        print(f"{split:15} {s:4} {len(xs):5} {sum(x['changed'] for x in xs):5} {g:5} {l:5}")
for s in (0, 1):
    xs = [x for x in out if x["split"] != "contest" and x["sample"] == s]
    g = sum(1 for x in xs if x["v"] == 1 and x["d"] != 1); l = sum(1 for x in xs if x["d"] == 1 and x["v"] != 1)
    print(f"표본 {s} 합계: 얻음 {g} · 잃음 {l} → {'얻음 ≥ 잃음 ✓' if g >= l else '✗'}")
print(f"새 데이터 합계: 얻음 {G} · 잃음 {L} · 부호 검정 한쪽 p = {sign_p(G, L):.3f} → {'✓' if sign_p(G, L) <= 0.05 else '✗'}")
c0 = {x["id"]: x for x in out if x["split"] == "contest" and x["sample"] == 0}
c1 = {x["id"]: x for x in out if x["split"] == "contest" and x["sample"] == 1}
changed = [q for q, x in c0.items() if x["changed"]]
agree = sum(1 for q in changed if c1[q]["d_top1"] == c0[q]["v_top1"])
print(f"대회 질문 250: 1위가 바뀌는 문항 {len(changed)}개(리더보드 최대 ±{len(changed)}) · 그중 Haiku 둘째 표본이 새 1위를 고른 문항 {agree}")
print("새 API 호출:", {s: llms[s].stats["api_calls"] for s in (0, 1)})
