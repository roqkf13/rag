import json

import pytest

from policy_rag.evaluation.domain.model import (
    MAX_SUBMISSION_BYTES,
    EvalItem,
    Evidence,
    Metrics,
    Submission,
)
from policy_rag.shared.domain.contest_rules import MAX_PASSAGE_CHARS, TOP_K

IDS = [f"q{i:03d}" for i in range(1, 251)]


def _full_entries(passage: str = "보험금 지급 사유") -> dict[str, list[str]]:
    return {qid: [passage] for qid in IDS}


def test_contest_rule_values():
    assert MAX_PASSAGE_CHARS == 500
    assert TOP_K == 5
    assert MAX_SUBMISSION_BYTES == 3_000_000


def test_evidence_rejects_text_without_bigrams():
    with pytest.raises(ValueError):
        Evidence("…")


def test_eval_item_requires_at_least_one_evidence():
    with pytest.raises(ValueError):
        EvalItem(id="d001", question="질문?", evidences=(), part=None, style="일상", src_page=1)


def test_submission_accepts_valid_entries_and_serializes_under_limit():
    entries = _full_entries("가" * MAX_PASSAGE_CHARS)
    entries["q001"] = ["나" * MAX_PASSAGE_CHARS] * TOP_K
    submission = Submission.create(entries, IDS)
    body = submission.to_json()
    assert len(body.encode("utf-8")) <= MAX_SUBMISSION_BYTES
    results = json.loads(body)["results"]
    assert [r["id"] for r in results] == IDS
    assert len(results[0]["contexts"]) == TOP_K


def test_submission_to_json_includes_questions_when_given():
    submission = Submission.create(_full_entries(), IDS)
    results = json.loads(submission.to_json({"q001": "질문 하나"}))["results"]
    assert results[0]["question"] == "질문 하나"


def test_submission_invariants_too_many_passages():
    entries = _full_entries()
    entries["q007"] = ["가나"] * (TOP_K + 1)
    with pytest.raises(ValueError, match="q007"):
        Submission.create(entries, IDS)


def test_submission_invariants_passage_too_long():
    entries = _full_entries()
    entries["q008"] = ["가" * (MAX_PASSAGE_CHARS + 1)]
    with pytest.raises(ValueError, match="q008"):
        Submission.create(entries, IDS)


def test_submission_invariants_empty_contexts():
    entries = _full_entries()
    entries["q009"] = []
    with pytest.raises(ValueError, match="q009"):
        Submission.create(entries, IDS)


def test_submission_invariants_blank_passage():
    entries = _full_entries()
    entries["q010"] = ["   "]
    with pytest.raises(ValueError, match="q010"):
        Submission.create(entries, IDS)


def test_submission_invariants_missing_id():
    entries = _full_entries()
    del entries["q250"]
    with pytest.raises(ValueError, match="q250"):
        Submission.create(entries, IDS)


def test_submission_invariants_unknown_id():
    entries = _full_entries()
    entries["q999"] = ["가나"]
    with pytest.raises(ValueError, match="q999"):
        Submission.create(entries, IDS)


def test_metrics_rejects_out_of_range_values():
    with pytest.raises(ValueError):
        Metrics(mrr5=1.2, hit1=0.0, hit5=0.0, n=1)
