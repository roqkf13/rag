from policy_rag.evaluation.domain.services import EquivalentClauseFinder

GOLD = "보험료의 납입을 연체하여 해지된 계약은 해지된 날부터 3년 이내에 부활을 청구할 수 있습니다."
RIDER_VERSION = "보험료의 납입을 연체하여 해지된 특약은 해지된 날부터 3년 이내에 부활을 청구할 수 있습니다."
FILLER = "이 조항은 전혀 관계없는 보장 내용과 지급 금액 기준을 설명하는 문장입니다. " * 20

PARTS = {
    "주계약": FILLER + GOLD + FILLER,
    "보철치료보장특약A10": FILLER + RIDER_VERSION + FILLER,
    "표준하체인수특약": FILLER,
}


def test_finds_near_identical_clause_in_other_parts_only():
    found = EquivalentClauseFinder(threshold=0.8).find(GOLD, PARTS, exclude_part="주계약")
    assert list(found) == ["보철치료보장특약A10"]
    assert RIDER_VERSION[5:-5] in found["보철치료보장특약A10"]
    assert len(found["보철치료보장특약A10"]) <= len(GOLD) + 10


def test_unrelated_text_is_not_matched():
    assert EquivalentClauseFinder(threshold=0.8).find("치석제거 치료는 연간 1회를 한도로 보험금을 지급합니다", PARTS,
                                                      exclude_part="주계약") == {}
