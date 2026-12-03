"""조립 루트: 실행 지문에 들어갈 바깥 입력을 모두 모으는지(모델은 올리지 않는다)."""
import json

from policy_rag.bootstrap import ROOT, run_inputs
from policy_rag.presets import PRESETS


def test_run_inputs_cover_code_files_device_and_full_configs():
    inputs = run_inputs(ROOT, PRESETS["dedup"])
    assert {"code_sha", "pdf_sha", "template_sha", "device", "segmentation", "retrieval"} <= set(inputs)
    assert json.loads(inputs["retrieval"])["rrf_k"] == 60  # 프리셋에 없는 기본값까지 들어간다
    assert "llm" not in inputs


def test_run_inputs_name_llm_when_preset_uses_it():
    assert "claude-haiku-5-5" in run_inputs(ROOT, PRESETS["haiku8"])["llm"]


def test_run_inputs_record_llm_effort_from_preset():
    preset = dict(PRESETS["haiku8"], llm_effort="medium")
    assert "effort=medium" in run_inputs(ROOT, preset)["llm"]


def test_run_inputs_record_llm_passes():
    preset = dict(PRESETS["haiku8"], llm_passes=2)
    assert "passes=2" in run_inputs(ROOT, preset)["llm"]


def test_presets_default_to_line_table_mode():
    assert PRESETS["haiku8"]["table_mode"] == "lines"


def test_presets_default_to_no_expansion():
    assert PRESETS["haiku8"]["expand_to"] is None


def test_presets_default_numbered_heading_margin():
    assert PRESETS["haiku8-cells"]["numbered_heading_max_x0"] == 50.0


def test_presets_default_expand_before_ratio_is_half():
    assert PRESETS["cells-expand500"]["expand_before_ratio"] == 0.5


def test_query_rewrite_counts_as_external_llm_and_is_fingerprinted():
    from policy_rag.bootstrap import uses_external_llm
    preset = dict(PRESETS["cells-expand500"], query_rewrite=True)
    assert PRESETS["cells-expand500"]["query_rewrite"] is False
    assert uses_external_llm(preset) and not uses_external_llm(PRESETS["dedup"])
    assert uses_external_llm(PRESETS["haiku8"])
    assert "rewrite=True" in run_inputs(ROOT, preset)["llm"]


def test_every_preset_model_has_a_pinned_revision_and_it_is_fingerprinted():
    from policy_rag.presets import MODEL_REVISIONS
    models = {p[key] for p in PRESETS.values() for key in ("dense", "reranker") if p[key]}
    assert models <= set(MODEL_REVISIONS)
    inputs = run_inputs(ROOT, PRESETS["dedup"])
    assert MODEL_REVISIONS["nlpai-lab/KURE-v1"] in inputs["models"]
    assert MODEL_REVISIONS["BAAI/bge-reranker-v2-m3"] in inputs["models"]


def test_presets_default_no_keep_margin():
    assert PRESETS["cells-expand500"]["llm_keep_margin"] is None


def test_presets_default_llm_view_is_passage():
    assert PRESETS["cells-expand500"]["llm_view"] == "passage"


def test_same_article_preset_changes_only_group_rule_and_is_fingerprinted():
    base, preset = PRESETS["cells-expand500"], PRESETS["same-article"]
    assert base["llm_group_first"] is None and preset["llm_group_first"] == "article"
    assert {k for k in preset if preset[k] != base[k]} == {"llm_group_first"}
    assert "group=article" in run_inputs(ROOT, preset)["llm"]
    assert "group=" not in run_inputs(ROOT, base)["llm"]


def test_haiku_high_preset_raises_effort_and_response_cap_only_and_is_fingerprinted():
    base, preset = PRESETS["cells-expand500"], PRESETS["haiku-high"]
    assert base["llm_max_tokens"] is None
    assert {k for k in preset if preset[k] != base[k]} == {"llm_effort", "llm_max_tokens"}
    assert (preset["llm_effort"], preset["llm_max_tokens"]) == ("high", 16000)
    llm = run_inputs(ROOT, preset)["llm"]
    assert "effort=high" in llm and "max_tokens=16000" in llm
    assert "max_tokens=" not in run_inputs(ROOT, base)["llm"]
