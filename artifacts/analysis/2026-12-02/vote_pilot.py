"""분석 전용: 표본 0·1이 엇갈린 문항에만 표본 2를 묻고, 세 순위를 순위 합으로 합쳐 1위를 정한다(단계별로 범위를 넓힌다).
사용: vote_pilot.py <나눔1,나눔2,...>  — stability.jsonl에서 그 나눔의 엇갈린 문항만 처리
"""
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

S = "artifacts/analysis/2026-12-02/"
splits = sys.argv[1].split(",")
stab = [r for r in map(json.loads, open(S + "stability.jsonl", encoding="utf-8")) if r["split"] in splits]
targets = {(r["split"], r["id"]) for r in stab if r["s0"]["top1"] != r["s1"]["top1"]}
print(f"대상 나눔 {splits}: 전체 {len(stab)}문항 중 엇갈린 {len(targets)}문항만 표본 2를 묻는다")

app = App()
prepared = app.prepare("cells-expand500")
r = prepared.retriever
first, top_m, cfg = r._reranker._first, r._reranker._top_m, r._config
key = load_api_key(Path(".env"))
judges = [HaikuReranker(CachedHaiku(Path("artifacts/llm_cache"), api_key=key, sample=s)) for s in (0, 1, 2)]
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)
texts = {}
for s in splits:
    if s == "contest":
        texts.update({("contest", q): (t, None) for q, t in app.load_contest_questions().run().items()})
    else:
        texts.update({(s, it.id): (it.question, it) for it in app.load_eval_set().run(s)})

results = []
for key_ in sorted(targets):
    question, item = texts[key_]
    query = Query(question, r._resolver.resolve(question))
    fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
    pool = [r._passages[c.passage_idx] for c in fused]
    ce = first.rerank(query, [p.index_text for p in pool])
    order = sorted(range(len(pool)), key=lambda i: -ce[i])
    top, rest = order[:top_m], order[top_m:]
    rank_sum = {i: 0 for i in top}
    for j in judges:
        hk = j.rerank(query, [pool[i].index_text for i in top])
        for pos, idx in enumerate(sorted(range(len(top)), key=lambda x: -hk[x])):
            rank_sum[top[idx]] += pos
    voted = sorted(top, key=lambda i: (rank_sum[i], top.index(i))) + rest
    ranked = [pool[i] for i in voted]
    kept = [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
    hit = None
    if item is not None:
        hit = next((k for k, p in enumerate(kept, 1) if judge.is_hit(expander.expand(p).text, item.evidences)), None)
    results.append({"split": key_[0], "id": key_[1], "voted_first_hit": hit, "voted_top1": kept[0].id})
json.dump(results, open(S + f"vote_{'_'.join(splits)}.json", "w"), ensure_ascii=False)
by_key = {(x["split"], x["id"]): x for x in stab}
if any(x["split"] != "contest" for x in results):
    n = len([x for x in stab if x["split"] != "contest"])
    h0 = sum(1 for x in stab if x["s0"]["first_hit"] == 1)
    hv = h0 - sum(1 for x in results if by_key[(x["split"], x["id"])]["s0"]["first_hit"] == 1) + sum(1 for x in results if x["voted_first_hit"] == 1)
    print(f"엇갈린 문항 1위 정답: 표본0 {sum(1 for x in results if by_key[(x['split'], x['id'])]['s0']['first_hit'] == 1)} · "
          f"표본1 {sum(1 for x in results if by_key[(x['split'], x['id'])]['s1']['first_hit'] == 1)} · 다수결 {sum(1 for x in results if x['voted_first_hit'] == 1)} / {len(results)}")
    print(f"나눔 전체 Hit@1: 지금 {h0}/{n} = {h0/n:.3f} → 다수결 {hv}/{n} = {hv/n:.3f}")
print("새 호출:", judges[2]._llm.stats["api_calls"], "· 비용 약 $", round((judges[2]._llm.stats["input_tokens"] * 0.1 + judges[2]._llm.stats["output_tokens"] * 0.5) / 1e6, 4))
