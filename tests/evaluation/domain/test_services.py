"""손으로 계산한 예 (3문항):
- d1: 1위 패시지가 근거를 담음 → 역순위 1
- d2: 3위에서 처음 맞힘 → 역순위 1/3
- d3: 5위 안에 없음 → 0
MRR@5 = (1 + 1/3 + 0) / 3, Hit@1 = 1/3, Hit@5 = 2/3
"""
import pytest

from policy_rag.evaluation.domain.model import EvalItem, Evidence
from policy_rag.evaluation.domain.services import EvidenceJudge, MetricsCalculator

EVIDENCE_A = "계약일부터 90일이 지난 날의 다음 날부터 보장합니다"
EVIDENCE_B = "보험료 납입이 연체되어 해지된 계약은 3년 이내에 부활을 청구할 수 있습니다"
EVIDENCE_C = "치석제거 치료는 연간 1회를 한도로 보험금을 지급합니다"
NOISE = "이 조항은 관계없는 다른 내용입니다"


def _item(qid: str, evidence: str) -> EvalItem:
    return EvalItem(id=qid, question="질문", evidences=(Evidence(evidence),),
                    part=None, style="일상", src_page=1)


def test_judge_hits_when_coverage_reaches_threshold():
    judge = EvidenceJudge()
    passage = f"제3조 {EVIDENCE_A} 다만, 예외가 있습니다."
    assert judge.coverage(passage, Evidence(EVIDENCE_A)) == 1.0
    assert judge.is_hit(passage, (Evidence(EVIDENCE_A),))


def test_judge_misses_when_only_half_present():
    judge = EvidenceJudge()
    half = EVIDENCE_A[: len(EVIDENCE_A) // 2]
    assert not judge.is_hit(half, (Evidence(EVIDENCE_A),))


def test_judge_hits_if_any_of_several_evidences_covered():
    judge = EvidenceJudge()
    assert judge.is_hit(EVIDENCE_B, (Evidence(EVIDENCE_A), Evidence(EVIDENCE_B)))


def test_metrics_on_hand_computed_example():
    items = [_item("d1", EVIDENCE_A), _item("d2", EVIDENCE_B), _item("d3", EVIDENCE_C)]
    ranked = {
        "d1": [EVIDENCE_A, NOISE],
        "d2": [NOISE, NOISE, EVIDENCE_B],
        "d3": [NOISE] * 5,
    }
    metrics, first_hit = MetricsCalculator().calculate(ranked, items)
    assert metrics.mrr5 == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert metrics.hit1 == pytest.approx(1 / 3)
    assert metrics.hit5 == pytest.approx(2 / 3)
    assert metrics.n == 3
    assert first_hit == {"d1": 1, "d2": 3, "d3": None}


def test_metrics_ignore_passages_after_top_k():
    items = [_item("d1", EVIDENCE_A)]
    metrics, first_hit = MetricsCalculator().calculate({"d1": [NOISE] * 5 + [EVIDENCE_A]}, items)
    assert metrics.hit5 == 0.0
    assert first_hit == {"d1": None}


def test_metrics_count_missing_prediction_as_miss():
    items = [_item("d1", EVIDENCE_A), _item("d2", EVIDENCE_B)]
    metrics, _ = MetricsCalculator().calculate({"d1": [EVIDENCE_A]}, items)
    assert metrics.mrr5 == pytest.approx(0.5)
    assert metrics.n == 2


# --- 실제 대회 질문 모양(plain) ---
from policy_rag.evaluation.domain.model import SourceBlock  # noqa: E402
from policy_rag.evaluation.domain.services import LiteralnessMeter, assign_plain_styles  # noqa: E402
from policy_rag.policy.domain.model import Article, Block, BlockKind, Part, PartKind  # noqa: E402
from tests.evaluation.domain.test_dev_set_sampler import DOC as SAMPLER_DOC  # noqa: E402


def _blocks(name):
    part = SAMPLER_DOC.part(name)
    return [SourceBlock(part, part.articles[0], block) for block in part.articles[0].blocks]


def test_plain_styles_name_three_of_five_rider_blocks_and_ask_two_things_every_third():
    sources = _blocks("표준하체인수특약")[:5] + _blocks("주계약")[:4]
    plans = assign_plain_styles(sources)
    assert [mention for _, mention, _ in plans[:5]] == [True, True, True, False, False]
    assert [style for style, _, _ in plans[:3]] == ["특약 지정"] * 3
    assert all(style != "특약 지정" for style, _, _ in plans[3:])
    assert [two for _, _, two in plans] == [False, False, True] * 3


def test_plain_styles_name_rider_tables_but_keep_table_style():
    part = Part("보철치료보장특약", PartKind.RIDER, (Article("보철치료보장특약", "부표1", (
        Block("지급기준표 " * 20, 1, BlockKind.TABLE),)),))
    source = SourceBlock(part, part.articles[0], part.articles[0].blocks[0])
    assert assign_plain_styles([source]) == [("분류표", True, False)]


def test_literalness_counts_four_char_runs_found_in_policy_body_and_can_ignore_names():
    meter = LiteralnessMeter(SAMPLER_DOC)
    assert meter.ratio("보험금 지급 사유와 지급 제한에 관한 충분히 긴") == 1.0
    assert meter.ratio("돈은 언제 받을 수 있는지 궁금해요") == 0.0
    named = "표준하체인수특약 돈은 언제 받나요"
    assert meter.ratio(named) > 0.3
    assert meter.ratio(named, ignore=["표준하체인수특약"]) == 0.0
    assert meter.ratio("") == 1.0
