import json
from datetime import datetime

from policy_rag.evaluation.application.ports.inbound import RunStart
from policy_rag.evaluation.application.use_cases import LoadContestQuestions, LoadEvalSet, StartRun
from policy_rag.evaluation.domain.model import EvalItem, Evidence
from policy_rag.policy.domain.model import Passage
from tests.evaluation.application.test_evaluate_run import FakeArtifacts

CLOCK = lambda: datetime(2026, 12, 1, 13, 5, 9)
ITEMS = {"dev": [EvalItem("d001", "질문", (Evidence("근거 문장입니다"),), None, "일상 표현", 1)]}
PASSAGES = [Passage("p0", "패시지 원문", "주계약", "제1조", 1)]


def _start(**changes):
    values = dict(preset="hybrid", config={"lexical": True}, inputs={"code_sha": "c1", "pdf_sha": "p1"},
                  passages=PASSAGES, items_by_split=ITEMS, change="실험", seconds=2.0, llm_calls=3, llm_failures=1)
    values.update(changes)
    return RunStart(**values)


def test_start_run_builds_record_and_saves_config_with_inputs():
    artifacts = FakeArtifacts()
    record = StartRun(artifacts, CLOCK).run(_start())
    assert record.run_id.startswith("1201-130509-hybrid-") and record.created_at == "2026-12-01T13:05:09"
    assert (record.llm_calls, record.llm_failures, record.n_passages) == (3, 1, 1)
    saved = json.loads(artifacts.files[(record.run_id, "config.json")])
    assert saved["inputs"] == {"code_sha": "c1", "pdf_sha": "p1"} and saved["config"] == {"lexical": True}
    assert "code_sha" in record.config


def test_run_id_changes_when_any_input_changes():
    base = StartRun(FakeArtifacts(), CLOCK).run(_start())
    other_code = StartRun(FakeArtifacts(), CLOCK).run(_start(inputs={"code_sha": "c2", "pdf_sha": "p1"}))
    other_items = StartRun(FakeArtifacts(), CLOCK).run(_start(items_by_split={"dev": [
        EvalItem("d001", "다른 질문", (Evidence("근거 문장입니다"),), None, "일상 표현", 1)]}))
    assert base.run_id != other_code.run_id
    assert base.devset_sha != other_items.devset_sha and base.run_id != other_items.run_id


class FakeRepo:
    def load(self, name):
        return [name]


class FakeSource:
    def load(self):
        return {"q001": "질문"}


def test_loaders_delegate_to_outbound_ports():
    assert LoadEvalSet(FakeRepo()).run("dev") == ["dev"]
    assert LoadContestQuestions(FakeSource()).run() == {"q001": "질문"}
