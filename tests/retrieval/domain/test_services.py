import pytest

from policy_rag.retrieval.domain.model import Candidate, Query, RetrievalConfig
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion, RiderResolver

RIDERS = (
    "보철치료보장특약A10(무배당, 갱신형)",
    "보험금 대리청구 지정서비스특약Ⅱ",
    "특정신체부위·질병보장제한부 인수특약",
    "표준하체인수특약",
)


def test_query_rejects_blank_text():
    with pytest.raises(ValueError):
        Query("  ", None)


def test_config_validates_values():
    with pytest.raises(ValueError):
        RetrievalConfig(cand=3)
    with pytest.raises(ValueError):
        RetrievalConfig(rider_mode="unknown")


def test_rrf_sums_reciprocal_ranks():
    fused = RankFusion.rrf([[Candidate(1, 9.0), Candidate(2, 8.0)], [Candidate(2, 0.9), Candidate(3, 0.8)]], k=60)
    assert [c.passage_idx for c in fused] == [2, 1, 3]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_breaks_ties_by_passage_order():
    fused = RankFusion.rrf([[Candidate(5, 1.0)], [Candidate(4, 1.0)]], k=60)
    assert [c.passage_idx for c in fused] == [4, 5]


@pytest.mark.parametrize("question", [
    "보험금 대리청구 지정서비스특약II에서 대리인이 두 명이면?",
    "보험금대리청구지정서비스특약Ⅱ에서 대리청구인은?",
    "보험금 대리청구 지정서비스특약에서 대리인은 누구?",
])
def test_rider_resolver_variants(question):
    assert RiderResolver(RIDERS).resolve(question) == "보험금 대리청구 지정서비스특약Ⅱ"


def test_rider_resolver_handles_suffix_and_middle_dot():
    resolver = RiderResolver(RIDERS)
    assert resolver.resolve("보철치료보장특약A10에서 보장개시일은?") == RIDERS[0]
    assert resolver.resolve("보철치료보장특약의 감액 기간은?") == RIDERS[0]
    assert resolver.resolve("특정신체부위·질병보장제한부 인수특약의 분류표에서") == RIDERS[2]


def test_rider_resolver_routes_main_contract_only_when_enabled():
    assert RiderResolver(RIDERS, main_part_name="주계약").resolve("주계약 약관에서 치석 제거 조건은?") == "주계약"
    assert RiderResolver(RIDERS).resolve("주계약 약관에서 치석 제거 조건은?") is None
    assert RiderResolver(RIDERS).resolve("은행에서 보험료를 냈는데 영수증이 없어요") is None


def test_rider_name_wins_over_main_contract_mention():
    resolver = RiderResolver(RIDERS, main_part_name="주계약")
    assert resolver.resolve("표준하체인수특약은 주계약과 어떻게 다른가요?") == "표준하체인수특약"


def test_deduplicator_overlapping():
    base = "보험금 지급사유가 발생하면 회사는 서류를 받은 날부터 3영업일 이내에 보험금을 지급합니다. "
    texts = [base * 3, (base * 3)[20:] + "추가 문장입니다.", "전혀 다른 조항의 내용으로 청약 철회에 관한 것입니다."]
    assert Deduplicator(0.7).keep(texts) == [0, 2]


def test_contained_dedup_keeps_longer_passage_that_contains_shorter_earlier_one():
    short = "보험금 지급사유가 발생하면 회사는 3영업일 이내에 보험금을 지급합니다."
    long_ = short + " 다만, 지급사유의 조사나 확인이 필요한 때에는 접수 후 10영업일 이내에 지급합니다."
    assert Deduplicator(0.7).keep([short, long_]) == [0]
    assert Deduplicator(0.7, mode="contained").keep([short, long_]) == [0, 1]
    assert Deduplicator(0.7, mode="contained").keep([long_, short]) == [0]


def test_config_validates_dedup_mode():
    assert RetrievalConfig(dedup_mode="contained").dedup_mode == "contained"
    with pytest.raises(ValueError):
        RetrievalConfig(dedup_mode="other")
