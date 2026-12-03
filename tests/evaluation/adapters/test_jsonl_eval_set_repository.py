from policy_rag.evaluation.adapters.jsonl_eval_set_repository import JsonlEvalSetRepository
from policy_rag.evaluation.domain.model import EvalItem, Evidence


def test_round_trip(tmp_path):
    items = [EvalItem(id="d001", question="질문?", evidences=(Evidence("근거 문장입니다"),), part="표준하체인수특약",
                      style="특약 지정", src_page=223, part_name_src="표준하체인수특약")]
    repo = JsonlEvalSetRepository(tmp_path)
    repo.save("dev", items)
    assert repo.load("dev") == items
    assert (tmp_path / "dev.jsonl").exists()
