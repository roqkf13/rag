import json

import pytest

from policy_rag.evaluation.application.use_cases import EvaluateRun, ExportSubmission
from policy_rag.evaluation.domain.model import EvalItem, Evidence, RunRecord
from policy_rag.policy.domain.model import Passage


def _p(text, part="주계약"):
    return Passage("p", text, part, "", 1)

ITEMS = [EvalItem("d001", "질문 1", (Evidence("근거 문장 하나입니다"),), None, "일상 표현", 1),
         EvalItem("d002", "질문 2", (Evidence("근거 문장 둘입니다"),), "표준하체인수특약", "특약 지정", 2)]
RECORD = RunRecord(run_id="r1", created_at="2026-12-01T12:00:00", change="테스트", preset="p", config="{}",
                   passages_sha="abc", devset_sha="def", n_passages=10, seconds=1.5)


class FakeRunLog:
    def __init__(self):
        self.records = []

    def append(self, record):
        self.records.append(record)


class FakeArtifacts:
    def __init__(self):
        self.files = {}

    def save_text(self, run_id, name, text):
        self.files[(run_id, name)] = text
        return f"runs/{run_id}/{name}"


def test_evaluate_run_records_metrics_and_predictions():
    log, artifacts = FakeRunLog(), FakeArtifacts()
    preds = {"dev": {"d001": [_p("관계없음"), _p("근거 문장 하나입니다")], "d002": [_p("관계없음")]}}
    metrics = EvaluateRun(log, artifacts).run(RECORD, {"dev": ITEMS}, preds)
    assert metrics["dev"].mrr5 == pytest.approx(0.25)
    assert log.records[0].dev == metrics["dev"] and log.records[0].holdout is None
    rows = [json.loads(line) for line in artifacts.files[("r1", "dev_preds.jsonl")].splitlines()]
    assert [r["first_hit"] for r in rows] == [2, None]
    assert rows[1]["part"] == "표준하체인수특약" and rows[0]["contexts"][1] == "근거 문장 하나입니다"


def test_evaluate_run_appends_log_last_after_artifacts():
    log, artifacts = FakeRunLog(), FakeArtifacts()
    EvaluateRun(log, artifacts).run(RECORD, {"dev": ITEMS, "holdout": ITEMS}, {"dev": {}, "holdout": {}})
    assert len(log.records) == 1 and log.records[0].holdout is not None
    assert ("r1", "holdout_preds.jsonl") in artifacts.files


def test_export_submission_saves_valid_file():
    artifacts = FakeArtifacts()
    path = ExportSubmission(artifacts).run("r1", {"q001": "질문"}, {"q001": ["패시지 원문"]})
    assert path == "runs/r1/submission.json"
    body = json.loads(artifacts.files[("r1", "submission.json")])
    assert body == {"results": [{"id": "q001", "question": "질문", "contexts": ["패시지 원문"]}]}


def test_export_submission_rejects_invalid_and_saves_nothing():
    artifacts = FakeArtifacts()
    with pytest.raises(ValueError):
        ExportSubmission(artifacts).run("r1", {"q001": "질문"}, {"q001": ["가" * 501]})
    assert artifacts.files == {}


def test_strict_metric_counts_only_named_rider_passages():
    log, artifacts = FakeRunLog(), FakeArtifacts()
    gold = "근거 문장 둘입니다"
    preds = {"dev": {"d001": [_p("근거 문장 하나입니다")],
                     "d002": [_p(gold, "보철치료보장특약A10"), _p(gold, "표준하체인수특약")]}}
    metrics = EvaluateRun(log, artifacts).run(RECORD, {"dev": ITEMS}, preds)
    assert metrics["dev"].mrr5 == pytest.approx(1.0)
    assert log.records[0].dev_strict.mrr5 == pytest.approx((1 + 0.5) / 2)
    rows = [json.loads(line) for line in artifacts.files[("r1", "dev_preds.jsonl")].splitlines()]
    assert rows[1]["first_hit"] == 1 and rows[1]["first_hit_strict"] == 2
    assert rows[1]["context_parts"] == ["보철치료보장특약A10", "표준하체인수특약"]


def test_other_splits_are_recorded_as_extra():
    log, artifacts = FakeRunLog(), FakeArtifacts()
    EvaluateRun(log, artifacts).run(RECORD, {"holdout2": ITEMS}, {"holdout2": {"d001": [_p("근거 문장 하나입니다")]}})
    record = log.records[0]
    assert record.dev is None and record.extra["holdout2"].mrr5 == pytest.approx(0.5)
