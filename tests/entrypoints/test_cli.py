"""CLI(드라이빙 어댑터)는 가짜 App을 주입받아 API·모델 없이 테스트한다."""
from policy_rag.entrypoints.cli import main
from policy_rag.evaluation.application.ports.inbound import DevSetBuild
from policy_rag.policy.domain.model import PolicyDocument


class FakeInterpret:
    def __init__(self):
        self.paths = []

    def run(self, path):
        self.paths.append(path)
        return PolicyDocument(())


class FakeBuildDevSet:
    def __init__(self):
        self.calls = []

    def run(self, document, n_dev, n_holdout, seed):
        self.calls.append((n_dev, n_holdout, seed))
        return DevSetBuild([], [], 0)


class FakeApp:
    def __init__(self):
        self.interpret = FakeInterpret()
        self.dev = FakeBuildDevSet()
        self.dev_dirs = []
        self.pdf_path = "data/raw/policy.pdf"

    def interpret_policy(self, table_mode="lines"):
        self.table_mode = table_mode
        return self.interpret

    def build_dev_set(self, dev_dir=None):
        self.dev_dirs.append(dev_dir)
        return self.dev

    def llm_report(self):
        return "LLM 호출 0회"


def test_devset_command_calls_inbound_ports(capsys):
    app = FakeApp()
    code = main(["devset", "--n-dev", "4", "--n-holdout", "1", "--seed", "9", "--out", "tmp/dev"], app_factory=lambda: app)
    assert code == 0
    assert app.interpret.paths == ["data/raw/policy.pdf"]
    assert app.dev.calls == [(4, 1, 9)]
    assert app.dev_dirs == ["tmp/dev"]
    assert "dev 0" in capsys.readouterr().out


import pytest

from policy_rag.evaluation.domain.model import EvalItem, Evidence, Metrics
from policy_rag.policy.domain.model import Passage


class FakeRetriever:
    def __init__(self):
        self.questions = []

    def run(self, question):
        self.questions.append(question)
        return [Passage("p0", f"{question}의 근거", "주계약", "", 1)]


class FakeEvaluateRun:
    def __init__(self):
        self.calls = []

    def run(self, record, items_by_split, predictions_by_split):
        self.calls.append((record, items_by_split, predictions_by_split))
        return {split: Metrics(0.5, 0.4, 0.6, len(items)) for split, items in items_by_split.items()}


class FakeExport:
    def __init__(self):
        self.calls = []

    def run(self, run_id, questions, contexts):
        self.calls.append((run_id, questions, contexts))
        return f"runs/{run_id}/submission.json"


class FakeStartRun:
    def __init__(self):
        self.starts = []

    def run(self, start):
        from policy_rag.evaluation.domain.model import RunRecord
        self.starts.append(start)
        return RunRecord("r1", "t", start.change, start.preset, "{}", "a", "b", len(start.passages), start.seconds,
                         llm_calls=start.llm_calls, llm_failures=start.llm_failures)


class FakeLoader:
    def __init__(self, value):
        self.value, self.calls = value, []

    def run(self, *args):
        self.calls.append(args)
        return self.value(*args) if callable(self.value) else self.value


class FakeEvalApp(FakeApp):
    def __init__(self, uses_external_llm=False, llm_failures=0):
        from policy_rag.bootstrap import PreparedRun
        super().__init__()
        self.retriever_obj, self.evaluate, self.export = FakeRetriever(), FakeEvaluateRun(), FakeExport()
        self.start = FakeStartRun()
        self.eval_loader = FakeLoader(lambda split: [EvalItem(f"{split[0]}001", f"{split} 질문", (Evidence("근거 문장"),),
                                                              None, "일상 표현", 1)])
        self.question_loader = FakeLoader({"q001": "대회 질문"})
        self.presets = []
        self.prepared = lambda preset: PreparedRun(preset=preset, config={}, inputs={"code_sha": "x"}, passages=[],
                                                   retriever=self.retriever_obj, uses_external_llm=uses_external_llm)
        self.usage = {"api_calls": 3, "failures": llm_failures}

    def prepare(self, preset):
        self.presets.append(preset)
        return self.prepared(preset)

    def load_eval_set(self):
        return self.eval_loader

    def load_contest_questions(self):
        return self.question_loader

    def start_run(self):
        return self.start

    def evaluate_run(self):
        return self.evaluate

    def export_submission(self):
        return self.export

    def llm_usage(self):
        return self.usage


def test_eval_requires_change_before_touching_app():
    created = []
    with pytest.raises(SystemExit):
        main(["eval", "--preset", "p"], app_factory=lambda: created.append(1))
    assert created == []


def test_eval_runs_dev_and_records(capsys):
    app = FakeEvalApp()
    assert main(["eval", "--preset", "hybrid", "--change", "첫 실험"], app_factory=lambda: app) == 0
    record, items, preds = app.evaluate.calls[0]
    assert app.presets == ["hybrid"] and record.change == "첫 실험" and app.start.starts[0].inputs == {"code_sha": "x"}
    assert list(items) == ["dev"] and [p.text for p in preds["dev"]["d001"]] == ["dev 질문의 근거"]
    assert app.export.calls == []
    assert "dev MRR@5 0.5000" in capsys.readouterr().out


def test_eval_with_holdout_and_submit_exports_contest_answers():
    app = FakeEvalApp()
    main(["eval", "--preset", "hybrid", "--change", "제출", "--splits", "dev,holdout", "--submit"],
         app_factory=lambda: app)
    assert list(app.evaluate.calls[0][1]) == ["dev", "holdout"]
    run_id, questions, contexts = app.export.calls[0]
    assert run_id == "r1" and contexts == {"q001": ["대회 질문의 근거"]}


class FakeRecordLeaderboard:
    def __init__(self):
        self.calls = []

    def run(self, run_id, mrr5, hit1, hit5):
        self.calls.append((run_id, mrr5, hit1, hit5))


class FakeReadRunTable:
    def run(self):
        return [{"run_id": "r1", "preset": "hybrid", "change": "첫 실험", "dev_mrr5": "0.5000",
                 "holdout_mrr5": "", "lb_mrr5": "0.4000"}]


class FakeReportApp(FakeApp):
    def __init__(self):
        super().__init__()
        self.record_lb = FakeRecordLeaderboard()

    def record_leaderboard(self):
        return self.record_lb

    def run_table(self):
        return FakeReadRunTable()


def test_lb_command_records_scores():
    app = FakeReportApp()
    assert main(["lb", "--run-id", "r1", "--mrr5", "0.8", "--hit1", "0.7", "--hit5", "0.9"], app_factory=lambda: app) == 0
    assert app.record_lb.calls == [("r1", 0.8, 0.7, 0.9)]


def test_report_prints_markdown_table(capsys):
    assert main(["report"], app_factory=FakeReportApp) == 0
    out = capsys.readouterr().out
    assert "| run_id |" in out and "| r1 | hybrid | 첫 실험 | 0.5000 |  | 0.4000 |" in out


def test_submit_with_external_llm_preset_requires_explicit_flag(capsys):
    app = FakeEvalApp(uses_external_llm=True)
    code = main(["eval", "--preset", "haiku8", "--change", "B", "--submit"], app_factory=lambda: app)
    assert code == 2
    assert app.question_loader.calls == [] and app.retriever_obj.questions == [] and app.start.starts == []
    assert "--allow-external-llm" in capsys.readouterr().err


def test_external_llm_flag_allows_submission():
    app = FakeEvalApp(uses_external_llm=True)
    assert main(["eval", "--preset", "haiku8", "--change", "B", "--submit", "--allow-external-llm"],
                app_factory=lambda: app) == 0
    assert len(app.export.calls) == 1


def test_llm_failures_are_recorded_and_block_submission(capsys):
    app = FakeEvalApp(uses_external_llm=True, llm_failures=2)
    code = main(["eval", "--preset", "haiku8", "--change", "B", "--submit", "--allow-external-llm"],
                app_factory=lambda: app)
    assert code == 1
    assert app.export.calls == []
    assert app.start.starts[0].llm_failures == 2 and app.evaluate.calls
    assert "LLM 실패 2건" in capsys.readouterr().out


class FakeBuildEvalSet:
    def __init__(self):
        self.calls = []

    def run(self, document, name, n, seed, exclude=(), style=None, min_block_chars=80, exclude_by="page"):
        self.calls.append((name, n, seed, [i.id for i in exclude]))
        self.options = (style, min_block_chars)
        return [], 0


class FakeEvalSetApp(FakeApp):
    def __init__(self):
        super().__init__()
        self.builder = FakeBuildEvalSet()
        self.loader = FakeLoader(lambda split: [EvalItem(f"{split}-1", "질문", (Evidence("근거 문장"),), None, "일상 표현", 1)])

    def build_eval_set(self, evidence="short"):
        self.evidence = evidence
        return self.builder

    def load_eval_set(self):
        return self.loader


def test_evalset_command_excludes_existing_sets(capsys):
    app = FakeEvalSetApp()
    code = main(["evalset", "--name", "holdout2", "--n", "150", "--seed", "7", "--exclude", "dev,holdout"],
                app_factory=lambda: app)
    assert code == 0
    assert app.builder.calls == [("holdout2", 150, 7, ["dev-1", "holdout-1"])]
    assert "holdout2 0" in capsys.readouterr().out


class FakeAugment:
    def __init__(self):
        self.calls = []

    def run(self, document, source, target):
        self.calls.append((source, target))
        return [], 3


class FakeAugmentApp(FakeApp):
    def __init__(self):
        super().__init__()
        self.augmenter = FakeAugment()

    def augment_eval_set(self):
        return self.augmenter


def test_augment_command_makes_multi_sets(capsys):
    app = FakeAugmentApp()
    assert main(["augment", "--sets", "dev,holdout"], app_factory=lambda: app) == 0
    assert app.augmenter.calls == [("dev", "dev_multi"), ("holdout", "holdout_multi")]
    assert "dev → dev_multi: 근거를 더한 문항 3" in capsys.readouterr().out


def test_evalset_long_option_builds_multi_sentence_two_part_set():
    app = FakeEvalSetApp()
    assert main(["evalset", "--name", "dev_long", "--n", "150", "--seed", "11", "--exclude", "", "--long"],
                app_factory=lambda: app) == 0
    assert app.evidence == "long" and app.builder.options == ("복합 질문", 300)
    assert app.builder.calls == [("dev_long", 150, 11, [])]


def test_evalset_can_exclude_by_evidence_and_set_min_block():
    app = FakeEvalSetApp()
    calls = []
    original = app.builder.run
    def run(document, name, n, seed, exclude=(), style=None, min_block_chars=80, exclude_by="page"):
        calls.append((exclude_by, min_block_chars))
        return original(document, name, n, seed, exclude, style, min_block_chars)
    app.builder.run = run
    assert main(["evalset", "--name", "dev_long2", "--n", "150", "--seed", "12", "--exclude", "dev_long", "--long",
                 "--exclude-by", "evidence", "--min-block", "200"], app_factory=lambda: app) == 0
    assert calls == [("evidence", 200)]


def test_evalset_plain_shape_uses_cells_table_mode_and_default_min_block():
    app = FakeEvalSetApp()
    assert main(["evalset", "--name", "plain", "--n", "170", "--seed", "31", "--exclude", "dev",
                 "--exclude-by", "evidence", "--plain", "--table-mode", "cells"], app_factory=lambda: app) == 0
    assert app.evidence == "plain" and app.table_mode == "cells"
    assert app.builder.options == (None, 150)
