"""분석 전용(1단계): 지침 v1 그대로 생각 강도(effort)만 medium·high로 — v3 1단계와 같은 문항·기준."""
import json, sys, random, itertools, time
sys.path.insert(0, ".")
from pathlib import Path
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.adapters.haiku_reranker import SCHEMA, SYSTEM, HaikuReranker, _user_message, _valid_ranking
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import RankFusion
from policy_rag.shared.adapters.llm_cache import CachedHaiku
from policy_rag.shared.adapters.settings import load_api_key

S = "artifacts/analysis/2026-12-02/"
EFFORTS = sys.argv[1].split(",")
MAX_TOKENS = 16000  # 생각 토큰도 이 상한 안에 들어간다 — 강도를 올리면 1500으로는 잘릴 수 있다
stab = [r for r in map(json.loads, open(S + "stability.jsonl", encoding="utf-8")) if r["split"] != "contest"]
unstable = sorted((r["split"], r["id"]) for r in stab if r["s0"]["top1"] != r["s1"]["top1"])
stable = random.Random(0).sample(sorted((r["split"], r["id"]) for r in stab if r["s0"]["top1"] == r["s1"]["top1"]), 40)
app = App()
r = app.prepare("cells-expand500").retriever
first, top_m, cfg = r._reranker._first, r._reranker._top_m, r._config
key = load_api_key(Path(".env"))
cache = Path("artifacts/llm_cache")
v1 = {s: HaikuReranker(CachedHaiku(cache, api_key=key, sample=s)) for s in range(6)}
llms = {(e, s): CachedHaiku(cache, api_key=key, effort=e, sample=s) for e in EFFORTS for s in (0, 1)}
doc = app._policy_repository.load()
judge, expander = EvidenceJudge(), PassageExpander(doc, 500)
items = {(s, it.id): it for s in {k[0] for k in unstable + stable} for it in app.load_eval_set().run(s)}

prepared = []
for group, keys in (("unstable", unstable), ("stable", stable)):
    for key_ in keys:
        item = items[key_]
        query = Query(item.question, r._resolver.resolve(item.question))
        fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
        pool = [r._passages[c.passage_idx] for c in fused]
        ce = first.rerank(query, [p.index_text for p in pool])
        top = sorted(range(len(pool)), key=lambda i: -ce[i])[:top_m]
        texts = [pool[i].index_text for i in top]
        hits = [judge.is_hit(expander.expand(pool[top[j]]).text, item.evidences) for j in range(len(top))]
        v1_top = {}
        for s in (range(6) if group == "unstable" else (0,)):
            sc = v1[s].rerank(query, texts)
            v1_top[s] = max(range(len(texts)), key=lambda j: (sc[j], -j))
        prepared.append((group, key_, query, texts, hits, v1_top))

U = [p for p in prepared if p[0] == "unstable"]; St = [p for p in prepared if p[0] == "stable"]
fresh = (2, 3, 4, 5)
v1_acc = sum(sum(p[4][p[5][s]] for p in U) for s in fresh) / len(fresh)
v1_agree = sum(sum(p[5][a] == p[5][b] for p in U) for a, b in itertools.combinations(fresh, 2)) / (6 * len(U))
print(f"v1(low) 흔들린 {len(U)}문항: 새 표본 평균 정답 {v1_acc:.2f} · 일치율 {v1_agree:.0%} · 안 흔들린 {len(St)}문항 정답 {sum(p[4][p[5][0]] for p in St)}")
out = {}
for e in EFFORTS:
    t0 = time.time(); fails = 0
    def top1(s, query, texts):
        global fails
        reply = llms[(e, s)].complete_json(SYSTEM, _user_message(query, texts), SCHEMA, MAX_TOKENS)
        if not reply:
            fails += 1; return 0
        listed = _valid_ranking(reply.get("ranking", []), len(texts))
        return listed[0] if listed else 0
    res_u = [(top1(0, p[2], p[3]), top1(1, p[2], p[3])) for p in U]
    res_s = [top1(0, p[2], p[3]) for p in St]
    acc = [sum(p[4][res[i]] for p, res in zip(U, res_u)) for i in (0, 1)]
    agree = sum(a == b for a, b in res_u) / len(U)
    s_v1, s_e = sum(p[4][p[5][0]] for p in St), sum(p[4][j] for p, j in zip(St, res_s))
    st = {k: sum(llms[(e, s)].stats.get(k, 0) for s in (0, 1)) for k in ("api_calls", "input_tokens", "output_tokens")}
    cost = (st["input_tokens"] * 0.1 + st["output_tokens"] * 0.5) / 1e6
    print(f"[{e}] 흔들린 문항 정답 {acc} 평균 {sum(acc) / 2:.2f} · 일치율 {agree:.0%} · 안 흔들린 문항 정답 {s_e} (v1 {s_v1})")
    print(f"   (a) 일치율 ≥ 70%: {'✓' if agree >= 0.70 else '✗'} · (b) 정답 ≥ {v1_acc:.2f}: {'✓' if sum(acc) / 2 >= v1_acc else '✗'} · "
          f"(c) 손상 1개 이하: {'✓' if s_e >= s_v1 - 1 else '✗'} · 실패 {fails} · 호출 {st['api_calls']} · 출력 토큰 {st['output_tokens']:,} · 약 ${cost:.3f} · {time.time() - t0:.0f}초")
    out[e] = {"u": res_u, "s": res_s}
json.dump(out, open(S + "effort_stage1.json", "w"))
