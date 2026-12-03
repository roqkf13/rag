"""분석 전용: 흔들리는 문항에서 한 번 묻기 vs 다수결(3표)의 1위 일치율·정답 수를 비교한다."""
import json, sys, itertools
sys.path.insert(0, ".")
from pathlib import Path
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.adapters.haiku_reranker import HaikuReranker
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import RankFusion
from policy_rag.shared.adapters.llm_cache import CachedHaiku
from policy_rag.shared.adapters.settings import load_api_key

S = "artifacts/analysis/2026-12-02/"
stab = [r for r in map(json.loads, open(S + "stability.jsonl", encoding="utf-8")) if r["split"] != "contest"]
targets = sorted((r["split"], r["id"]) for r in stab if r["s0"]["top1"] != r["s1"]["top1"])
app = App()
prepared = app.prepare("cells-expand500")
r = prepared.retriever
first, top_m, cfg = r._reranker._first, r._reranker._top_m, r._config
key = load_api_key(Path(".env"))
llms = {s: CachedHaiku(Path("artifacts/llm_cache"), api_key=key, sample=s) for s in range(6)}
doc = app._policy_repository.load()
judge, expander = EvidenceJudge(), PassageExpander(doc, 500)
items = {(s, it.id): it for s in {t[0] for t in targets} for it in app.load_eval_set().run(s)}

rows = []
for key_ in targets:
    item = items[key_]
    query = Query(item.question, r._resolver.resolve(item.question))
    fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
    pool = [r._passages[c.passage_idx] for c in fused]
    ce = first.rerank(query, [p.index_text for p in pool])
    top = sorted(range(len(pool)), key=lambda i: -ce[i])[:top_m]
    orders = {}
    for s, llm in llms.items():
        hk = HaikuReranker(llm).rerank(query, [pool[i].index_text for i in top])
        orders[s] = [top[j] for j in sorted(range(len(top)), key=lambda j: -hk[j])]
    def vote(samples):
        rank_sum = {i: sum(orders[s].index(i) for s in samples) for i in top}
        return min(top, key=lambda i: (rank_sum[i], top.index(i)))
    hit = lambda i: judge.is_hit(expander.expand(pool[i]).text, item.evidences)
    rows.append({"single": {s: orders[s][0] for s in range(6)}, "voteA": vote([0, 1, 2]), "voteB": vote([3, 4, 5]),
                 "hit": {str(i): hit(i) for i in set([orders[s][0] for s in range(6)] + [vote([0, 1, 2]), vote([3, 4, 5])])}})
n = len(rows)
pairs = list(itertools.combinations([3, 4, 5], 2))
single_agree = sum(sum(1 for row in rows if row["single"][a] == row["single"][b]) for a, b in pairs) / (len(pairs) * n)
vote_agree = sum(1 for row in rows if row["voteA"] == row["voteB"]) / n
correct = lambda pick: sum(1 for row in rows if row["hit"][str(pick(row))])
print(f"흔들리는 {n}문항")
print(f"  한 번 묻기(표본 3·4·5끼리) 1위 일치율: {single_agree:.1%}")
print(f"  다수결 A(0·1·2) vs 다수결 B(3·4·5) 1위 일치율: {vote_agree:.1%}")
print(f"  1위 정답 수 — 표본별: " + " · ".join(f"{s}:{correct(lambda row, s=s: row['single'][s])}" for s in range(6))
      + f" | 다수결 A {correct(lambda row: row['voteA'])} · 다수결 B {correct(lambda row: row['voteB'])}")
print("새 호출:", sum(llms[s].stats["api_calls"] for s in (3, 4, 5)), "· 비용 약 $",
      round(sum(llms[s].stats["input_tokens"] * 0.1 + llms[s].stats["output_tokens"] * 0.5 for s in (3, 4, 5)) / 1e6, 4))
