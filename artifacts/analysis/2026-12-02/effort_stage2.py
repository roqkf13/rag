"""분석 전용(2단계): 생각 강도 high(지침 v1, max_tokens 16000) — 긴 근거셋 287문항, 표본 0·1, D(low)와 비교."""
import json, sys, time
sys.path.insert(0, ".")
from pathlib import Path
import policy_rag.retrieval.adapters.haiku_reranker as hr
hr.MAX_TOKENS = 16000  # 생각 토큰도 상한 안에 들어간다(1단계와 같은 요청 → 겹치는 문항은 캐시)
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion
from policy_rag.shared.adapters.llm_cache import CachedHaiku
from policy_rag.shared.adapters.settings import load_api_key

S = "artifacts/analysis/2026-12-02/"
EFFORT = sys.argv[1] if len(sys.argv) > 1 else "high"
d_first = {(x["split"], x["id"]): x["first_hit"] for x in json.load(open(S + "stage_attr.json"))}
app = App()
r = app.prepare("cells-expand500").retriever
first, top_m, cfg = r._reranker._first, r._reranker._top_m, r._config
key = load_api_key(Path(".env"))
llms = {s: CachedHaiku(Path("artifacts/llm_cache"), api_key=key, effort=EFFORT, sample=s) for s in (0, 1)}
judges = {s: hr.HaikuReranker(llm) for s, llm in llms.items()}
doc = app._policy_repository.load()
judge, dedup, expander = EvidenceJudge(), Deduplicator(0.7), PassageExpander(doc, 500)
t0 = time.time(); rows = []
for split in ("dev_long", "dev_long2"):
    for item in app.load_eval_set().run(split):
        query = Query(item.question, r._resolver.resolve(item.question))
        fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
        pool = [r._passages[c.passage_idx] for c in fused]
        ce = first.rerank(query, [p.index_text for p in pool])
        order = sorted(range(len(pool)), key=lambda i: -ce[i])
        top, rest = order[:top_m], order[top_m:]
        row = {"split": split, "id": item.id, "d": d_first[(split, item.id)]}
        for s, j in judges.items():
            sc = j.rerank(query, [pool[i].index_text for i in top])
            ranked = [pool[i] for i in [top[k] for k in sorted(range(len(top)), key=lambda k: -sc[k])] + rest]
            kept = [ranked[i] for i in dedup.keep([p.text for p in ranked])][:5]
            row[f"top1_{s}"] = kept[0].id
            row[f"h{s}"] = next((k for k, p in enumerate(kept, 1) if judge.is_hit(expander.expand(p).text, item.evidences)), None)
        rows.append(row)
json.dump(rows, open(S + f"effort_stage2_{EFFORT}.json", "w"))
mrr = lambda xs, k: sum(1 / x[k] for x in xs if x[k]) / len(xs)
for name, xs in (("dev_long", [x for x in rows if x["split"] == "dev_long"]), ("dev_long2", [x for x in rows if x["split"] == "dev_long2"]), ("합계 287", rows)):
    d1 = sum(x["d"] == 1 for x in xs); h = [sum(x[f"h{s}"] == 1 for x in xs) for s in (0, 1)]
    agree = sum(x["top1_0"] == x["top1_1"] for x in xs) / len(xs)
    print(f"{name:9} n={len(xs)} · Hit@1 D(low) {d1} → {EFFORT} {h} 평균 {sum(h) / 2:.1f} · MRR@5 D {mrr(xs, 'd'):.4f} → {mrr(xs, 'h0'):.4f}/{mrr(xs, 'h1'):.4f} · {EFFORT} 표본끼리 1위 일치 {agree:.1%}")
agree = sum(x["top1_0"] == x["top1_1"] for x in rows) / len(rows)
h = sum(sum(x[f"h{s}"] == 1 for x in rows) for s in (0, 1)) / 2
ok_split = all(sum(sum(x[f"h{s}"] == 1 for x in rows if x["split"] == sp) for s in (0, 1)) / 2 >= sum(x["d"] == 1 for x in rows if x["split"] == sp) for sp in ("dev_long", "dev_long2"))
print(f"(a) 일관성 ≥ 95%: {'✓' if agree >= 0.95 else '✗'} ({agree:.1%}) · (b) 정확도 287 ≥ 270 그리고 두 셋 각각 D 이상: {'✓' if h >= 270 and ok_split else '✗'}")
st = {k: sum(l.stats.get(k, 0) for l in llms.values()) for k in ("api_calls", "cache_hits", "failures", "input_tokens", "output_tokens")}
print(f"호출 {st['api_calls']} · 캐시 {st['cache_hits']} · 실패 {st['failures']} · 약 ${(st['input_tokens'] * 0.1 + st['output_tokens'] * 0.5) / 1e6:.3f} · {time.time() - t0:.0f}초")
