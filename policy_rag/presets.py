"""실험 프리셋(설정 데이터). 새 프리셋은 `_derive(이전 프리셋, 바꾼 것)`으로 한 가지씩만 바꿔 만든다.

키: segmentation(SegmentationPolicy) · index_field(text|index_text) · lexical(bool) · dense(모델 이름|None) ·
reranker(모델 이름|None) · route_main(「주계약」 언급도 라우팅) · llm_rerank_top(재순위 상위 N개를 Haiku로 다시 줄 세움|None) ·
llm_effort(Haiku effort) · table_mode(lines: 줄 높이로 표 행 추정 | cells: PyMuPDF 표 인식) ·
numbered_heading_max_x0(「N. 제목」 소제목 왼쪽 여백 한계) · llm_passes(Haiku에 순서를 바꿔 몇 번 묻나: 1|2) · llm_prompt(Haiku 지침 판: v1|v2) · expand_to(고른 패시지를 앞뒤 원문으로 넓힐 길이|None) · expand_before_ratio(늘릴 몫 중 앞쪽 비율) · query_rewrite(Haiku로 약관 용어 검색어를 더 만들어 함께 검색) ·
llm_keep_margin(교차 인코더 1·2위 점수 차가 이 값 이상이면 Haiku가 뒤집지 못하게 그 1위를 지킴|None) ·
llm_view(Haiku에 보여 줄 글: passage 원래 패시지 | widened 같은 부 앞뒤 원문으로 500자까지 넓힌 글) ·
llm_group_first(article: Haiku 1위와 같은 조항의 후보가 상위 N개에 더 있으면 그중 교차 인코더 최고점을 1위로|None) ·
llm_max_tokens(Haiku 재순위 응답 상한 — 생각 토큰 포함|None이면 1500) ·
retrieval(RetrievalConfig). 결과는 `runs.csv`·`README.md` 「Run 기록 표」.
"""
import json

E5_SMALL = "intfloat/multilingual-e5-small"
BGE_RERANKER = "BAAI/bge-reranker-v2-m3"
BGE_RERANKER_KO = "dragonkue/bge-reranker-v2-m3-ko"
BGE_M3 = "BAAI/bge-m3"
KURE = "nlpai-lab/KURE-v1"

# Hugging Face 모델 판(커밋) 고정 — 모델 주인이 새 판을 올려도 결과가 바뀌지 않게(2026-12-02, 그때까지 쓰던 스냅샷)
MODEL_REVISIONS = {
    E5_SMALL: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    BGE_M3: "5617a9f61b028005a4858fdac845db406aefb181",
    KURE: "444abe2a0ef1d6fd226b31de0b94133430b4de8e",
    BGE_RERANKER: "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    BGE_RERANKER_KO: "2aca5884ecac490192af9ebd86836d9073d826cd",
}

PRESETS: dict[str, dict] = {
    "baseline": {
        "segmentation": {"mode": "page", "max_len": 500, "min_len": 0, "overlap": 100}, "table_mode": "lines",
        "numbered_heading_max_x0": 50.0,
        "index_field": "text", "lexical": False, "dense": E5_SMALL, "reranker": None, "route_main": False,
        "llm_rerank_top": None, "llm_effort": "low", "llm_passes": 1,
        "llm_prompt": "v1", "expand_to": None, "expand_before_ratio": 0.5,
        "query_rewrite": False, "llm_keep_margin": None, "llm_view": "passage", "llm_group_first": None,
        "llm_max_tokens": None,
        "retrieval": {"cand": 5, "rider_mode": None, "dedup_threshold": None},
    },
}


def _derive(base: str, **changes: dict | str | bool | None) -> dict:
    preset = json.loads(json.dumps(PRESETS[base]))
    for key, value in changes.items():
        if isinstance(value, dict):
            preset[key].update(value)
        else:
            preset[key] = value
    return preset


PRESETS["article-e5s"] = _derive("baseline", segmentation={"mode": "article", "min_len": 150, "overlap": 150},
                                 index_field="index_text")
PRESETS["article-bm25"] = _derive("article-e5s", lexical=True, dense=None)
PRESETS["hybrid-e5s"] = _derive("article-e5s", lexical=True)
PRESETS["hybrid-bgem3"] = _derive("hybrid-e5s", dense=BGE_M3)
PRESETS["hybrid-kure"] = _derive("hybrid-e5s", dense=KURE)
PRESETS["kure-rerank"] = _derive("hybrid-kure", reranker=BGE_RERANKER, retrieval={"cand": 30})
PRESETS["rider-filter"] = _derive("kure-rerank", retrieval={"rider_mode": "filter"})
PRESETS["rider-prefer"] = _derive("kure-rerank", retrieval={"rider_mode": "prefer"})
PRESETS["dedup"] = _derive("kure-rerank", retrieval={"dedup_threshold": 0.7})
PRESETS["cand50"] = _derive("kure-rerank", retrieval={"cand": 50})
PRESETS["overlap250"] = _derive("kure-rerank", segmentation={"overlap": 250})
PRESETS["rerank-ko"] = _derive("dedup", reranker=BGE_RERANKER_KO)
PRESETS["haiku8"] = _derive("dedup", llm_rerank_top=8)

# 개선 실험(2026-12-01 오후) — 기준은 리더보드 1위 후보 B(haiku8), 개선용 셋은 dev+holdout(282)
PRESETS["haiku12"] = _derive("haiku8", llm_rerank_top=12)
PRESETS["haiku8-med"] = _derive("haiku8", llm_effort="medium")
PRESETS["haiku8-contained"] = _derive("haiku8", retrieval={"dedup_mode": "contained"})
PRESETS["haiku8-2pass"] = _derive("haiku8", llm_passes=2)
PRESETS["dedup-cells"] = _derive("dedup", table_mode="cells")
PRESETS["haiku8-cells"] = _derive("haiku8", table_mode="cells")
PRESETS["haiku8-v2"] = _derive("haiku8", llm_prompt="v2")
PRESETS["cells-v2"] = _derive("haiku8-cells", llm_prompt="v2")
PRESETS["cells-expand500"] = _derive("haiku8-cells", expand_to=500)
PRESETS["cells-h60"] = _derive("haiku8-cells", numbered_heading_max_x0=60.0)
PRESETS["widen-first"] = _derive("cells-expand500", retrieval={"widen_stage": "candidates"})
PRESETS["expand-forward"] = _derive("cells-expand500", expand_before_ratio=0.25)
PRESETS["rewrite"] = _derive("cells-expand500", query_rewrite=True)
PRESETS["guard30"] = _derive("cells-expand500", llm_keep_margin=0.3)
PRESETS["wide-view"] = _derive("cells-expand500", llm_view="widened")
PRESETS["same-article"] = _derive("cells-expand500", llm_group_first="article")
# 생각 강도를 올리면 생각 토큰도 응답 상한 안에 들어가므로 상한을 함께 올린다(한 방법의 두 설정)
PRESETS["haiku-high"] = _derive("cells-expand500", llm_effort="high", llm_max_tokens=16000)
