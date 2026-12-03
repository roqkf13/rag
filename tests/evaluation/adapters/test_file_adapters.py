import csv
import json

import pytest

from policy_rag.evaluation.adapters.csv_run_log import RUN_LOG_COLUMNS, CsvRunLog
from policy_rag.evaluation.adapters.file_run_artifacts import FileRunArtifacts
from policy_rag.evaluation.adapters.template_question_source import TemplateQuestionSource
from policy_rag.evaluation.domain.model import Metrics, RunRecord

RECORD = RunRecord(run_id="r1", created_at="2026-12-01T12:00:00", change="한글 변경", preset="p", config="{}",
                   passages_sha="abc", devset_sha="def", n_passages=10, seconds=1.5,
                   dev=Metrics(0.5, 0.4, 0.6, 200), dev_strict=Metrics(0.45, 0.4, 0.6, 200))


def test_csv_run_log_creates_header_and_appends(tmp_path):
    path = tmp_path / "runs.csv"
    log = CsvRunLog(path)
    log.append(RECORD)
    log.append(RECORD)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert list(rows[0]) == list(RUN_LOG_COLUMNS)
    assert len(rows) == 2 and rows[0]["change"] == "한글 변경" and rows[0]["dev_mrr5"] == "0.5000"
    assert rows[0]["holdout_mrr5"] == "" and "lb_mrr5" not in rows[0]
    assert rows[0]["dev_strict_mrr5"] == "0.4500" and rows[0]["holdout_strict_mrr5"] == ""


def test_csv_run_log_refuses_different_header(tmp_path):
    path = tmp_path / "runs.csv"
    path.write_text("other,header\n", encoding="utf-8-sig")
    with pytest.raises(ValueError):
        CsvRunLog(path).append(RECORD)
    assert path.read_text(encoding="utf-8-sig") == "other,header\n"


def test_file_run_artifacts_saves_under_run_dir(tmp_path):
    path = FileRunArtifacts(tmp_path).save_text("r1", "config.json", "{}")
    assert (tmp_path / "r1" / "config.json").read_text(encoding="utf-8") == "{}"
    assert path == str(tmp_path / "r1" / "config.json")


def test_template_question_source_reads_ids_in_order(tmp_path):
    path = tmp_path / "template.json"
    path.write_text(json.dumps({"results": [{"id": "q002", "question": "둘", "contexts": []},
                                            {"id": "q001", "question": "하나", "contexts": []}]},
                               ensure_ascii=False), encoding="utf-8")
    assert list(TemplateQuestionSource(path).load().items()) == [("q002", "둘"), ("q001", "하나")]


def test_csv_run_log_rows_reads_back(tmp_path):
    log = CsvRunLog(tmp_path / "runs.csv")
    assert log.rows() == []
    log.append(RECORD)
    assert log.rows()[0]["run_id"] == "r1" and log.rows()[0]["dev_mrr5"] == "0.5000"


def test_leaderboard_log_appends_and_reads(tmp_path):
    from policy_rag.evaluation.adapters.csv_leaderboard_log import CsvLeaderboardLog
    log = CsvLeaderboardLog(tmp_path / "leaderboard.csv")
    log.append("r1", Metrics(0.8, 0.7, 0.9, 250), "2026-12-01T13:00:00")
    log.append("r2", Metrics(0.85, 0.8, 0.92, 250), "2026-12-01T14:00:00")
    rows = log.rows()
    assert [r["run_id"] for r in rows] == ["r1", "r2"] and rows[1]["lb_mrr5"] == "0.8500"


def test_csv_run_log_records_llm_counts(tmp_path):
    from dataclasses import replace
    log = CsvRunLog(tmp_path / "runs.csv")
    log.append(replace(RECORD, llm_calls=185, llm_failures=0))
    row = log.rows()[0]
    assert row["llm_calls"] == "185" and row["llm_failures"] == "0"


def test_csv_run_log_records_extra_splits_as_json(tmp_path):
    from dataclasses import replace
    log = CsvRunLog(tmp_path / "runs.csv")
    log.append(replace(RECORD, extra={"holdout2": Metrics(0.9, 0.8, 0.95, 67)}))
    extra = json.loads(log.rows()[0]["extra_splits"])
    assert extra == {"holdout2": {"mrr5": 0.9, "hit1": 0.8, "hit5": 0.95, "n": 67}}
