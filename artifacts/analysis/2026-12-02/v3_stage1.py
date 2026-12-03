"""분석 전용(1단계): 「단계를 나눈 생각」 판(v3) — 흔들린 38문항 + 안 흔들린 40문항에서 v1과 비교."""
import json, sys, random, itertools
sys.path.insert(0, ".")
from pathlib import Path
from policy_rag.bootstrap import App
from policy_rag.evaluation.domain.services import EvidenceJudge
from policy_rag.policy.domain.services import PassageExpander
from policy_rag.retrieval.adapters.haiku_reranker import SYSTEM, HaikuReranker, _user_message, _valid_ranking
from policy_rag.retrieval.domain.model import Query
from policy_rag.retrieval.domain.services import RankFusion
from policy_rag.shared.adapters.llm_cache import CachedHaiku
from policy_rag.shared.adapters.settings import load_api_key

S = "artifacts/analysis/2026-12-02/"
OLD_OUT = """# 출력
reason에 판단 근거를 한 문장으로 적고, ranking에 패시지 번호를 관련 높은 순서로 적는다."""
NEW_OUT = """# 출력
아래 순서대로 적는다.
1. asks: 질문이 묻는 것을 한 줄로 적는다. 두 가지를 물으면 둘 다 적는다.
2. checks: 패시지마다 number와 quote를 적는다. quote에는 질문의 답이 실제로 적힌 문장을 그 패시지에서 그대로 짧게(40자 이내) 옮긴다.
   답이 적혀 있지 않으면 "없음"이라고 적는다. 질문과 같은 낱말만 있고 답이 없으면 "없음"이다.
3. ranking: quote가 있는 패시지를 앞에 두고, 그중 질문이 묻는 것을 더 많이 담은 패시지를 먼저 적는다."""
assert SYSTEM.count(OLD_OUT) == 1
SYSTEM_V3 = SYSTEM.replace(OLD_OUT, NEW_OUT)
SCHEMA_V3 = {"type": "object", "properties": {
    "asks": {"type": "string"},
    "checks": {"type": "array", "items": {"type": "object", "properties": {"number": {"type": "integer"}, "quote": {"type": "string"}},
                                          "required": ["number", "quote"], "additionalProperties": False}},
    "ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["asks", "checks", "ranking"], "additionalProperties": False}
MAX_TOKENS_V3 = 3000

stab = [r for r in map(json.loads, open(S + "stability.jsonl", encoding="utf-8")) if r["split"] != "contest"]
unstable = sorted((r["split"], r["id"]) for r in stab if r["s0"]["top1"] != r["s1"]["top1"])
stable = random.Random(0).sample(sorted((r["split"], r["id"]) for r in stab if r["s0"]["top1"] == r["s1"]["top1"]), 40)
app = App()
r = app.prepare("cells-expand500").retriever
first, top_m, cfg = r._reranker._first, r._reranker._top_m, r._config
key = load_api_key(Path(".env"))
cache = Path("artifacts/llm_cache")
v1 = {s: HaikuReranker(CachedHaiku(cache, api_key=key, sample=s)) for s in range(6)}
v3 = {s: CachedHaiku(cache, api_key=key, sample=s) for s in (0, 1)}
doc = app._policy_repository.load()
judge, expander = EvidenceJudge(), PassageExpander(doc, 500)
items = {(s, it.id): it for s in {k[0] for k in unstable + stable} for it in app.load_eval_set().run(s)}

def v3_top(llm, query, texts):
    reply = llm.complete_json(SYSTEM_V3, _user_message(query, texts), SCHEMA_V3, MAX_TOKENS_V3)
    if not reply:
        return 0, True
    listed = _valid_ranking(reply.get("ranking", []), len(texts))
    return (listed[0] if listed else 0), False

rows = []
for group, keys in (("unstable", unstable), ("stable", stable)):
    for key_ in keys:
        item = items[key_]
        query = Query(item.question, r._resolver.resolve(item.question))
        fused = RankFusion.rrf([ix.search(query, cfg.cand) for ix in r._indexes], cfg.rrf_k)[: cfg.cand]
        pool = [r._passages[c.passage_idx] for c in fused]
        ce = first.rerank(query, [p.index_text for p in pool])
        top = sorted(range(len(pool)), key=lambda i: -ce[i])[:top_m]
        texts = [pool[i].index_text for i in top]
        hit = lambda j: judge.is_hit(expander.expand(pool[top[j]]).text, item.evidences)
        samples_v1 = range(6) if group == "unstable" else (0,)
        v1_top = {}
        for s in samples_v1:
            sc = v1[s].rerank(query, texts)
            v1_top[s] = max(range(len(texts)), key=lambda j: (sc[j], -j))
        v3_samples = (0, 1) if group == "unstable" else (0,)
        v3_res = {s: v3_top(v3[s], query, texts) for s in v3_samples}
        rows.append({"group": group, "key": key_, "v1": {s: [j, hit(j)] for s, j in v1_top.items()},
                     "v3": {s: [j, hit(j), failed] for s, (j, failed) in v3_res.items()}})
json.dump(rows, open(S + "v3_stage1.json", "w"), ensure_ascii=False)

U = [x for x in rows if x["group"] == "unstable"]; St = [x for x in rows if x["group"] == "stable"]
fresh = (2, 3, 4, 5)
v1_acc = sum(sum(x["v1"][s][1] for x in U) for s in fresh) / len(fresh)
v1_agree = sum(sum(x["v1"][a][0] == x["v1"][b][0] for x in U) for a, b in itertools.combinations(fresh, 2)) / (6 * len(U))
v3_acc = sum(sum(x["v3"][s][1] for x in U) for s in (0, 1)) / 2
v3_agree = sum(x["v3"][0][0] == x["v3"][1][0] for x in U) / len(U)
print(f"흔들린 {len(U)}문항: v1 새 표본 평균 정답 {v1_acc:.2f} · 일치율 {v1_agree:.0%} | v3 두 표본 정답 {[sum(x['v3'][s][1] for x in U) for s in (0, 1)]} 평균 {v3_acc:.2f} · 일치율 {v3_agree:.0%}")
print(f"  (a) 일관성 v3 ≥ 70%: {'✓' if v3_agree >= 0.70 else '✗'} · (b) 정확도 v3 ≥ {v1_acc:.2f}: {'✓' if v3_acc >= v1_acc else '✗'}")
s_v1 = sum(x["v1"][0][1] for x in St); s_v3 = sum(x["v3"][0][1] for x in St)
print(f"안 흔들린 {len(St)}문항: v1 {s_v1} · v3 {s_v3} → (c) 손상 1개 이하: {'✓' if s_v3 >= s_v1 - 1 else '✗'}")
fails = sum(x["v3"][s][2] for x in rows for s in x["v3"])
print("v3 실패(응답 없음):", fails, "· 새 호출:", sum(v3[s].stats["api_calls"] for s in v3), "· v1 새 호출(0이어야):", sum(v1[s]._llm.stats["api_calls"] for s in v1))
