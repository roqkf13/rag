import pytest

from policy_rag.evaluation.application.use_cases import ReadRunTable, RecordLeaderboard


class FakeHistory:
    def rows(self):
        return [{"run_id": "r1", "preset": "a", "change": "첫", "dev_mrr5": "0.5000"},
                {"run_id": "r2", "preset": "b", "change": "둘", "dev_mrr5": "0.6000"}]


class FakeLeaderboard:
    def __init__(self):
        self.appended = []

    def append(self, run_id, metrics, submitted_at):
        self.appended.append((run_id, metrics, submitted_at))

    def rows(self):
        return [{"run_id": "r2", "lb_mrr5": "0.7000", "lb_hit1": "0.6000", "lb_hit5": "0.8000",
                 "submitted_at": "t"}]


def test_run_table_joins_leaderboard_scores():
    table = ReadRunTable(FakeHistory(), FakeLeaderboard()).run()
    assert table[0]["lb_mrr5"] == "" and table[1]["lb_mrr5"] == "0.7000"


def test_record_leaderboard_validates_run_and_values():
    board = FakeLeaderboard()
    use_case = RecordLeaderboard(FakeHistory(), board, clock=lambda: "now")
    use_case.run("r1", 0.8, 0.7, 0.9)
    assert board.appended[0][0] == "r1" and board.appended[0][1].mrr5 == 0.8 and board.appended[0][2] == "now"
    with pytest.raises(ValueError):
        use_case.run("없는-run", 0.8, 0.7, 0.9)
    with pytest.raises(ValueError):
        use_case.run("r1", 1.8, 0.7, 0.9)
    assert len(board.appended) == 1
