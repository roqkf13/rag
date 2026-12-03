from policy_rag.policy.domain.model import Article, Block, BlockKind, Part, PartKind, Passage, PolicyDocument
from policy_rag.policy.domain.services import PassageExpander

BODY = "".join(f"문장{i:02d}은 보험금 지급 조건을 설명합니다. " for i in range(40))  # 약 1,000자
RIDER = "특약 본문 문장입니다. " * 30


def _doc():
    main = Part("주계약", PartKind.MAIN, (
        Article("주계약", "", (Block("목차 줄 " * 20, 1, BlockKind.TOC),)),
        Article("주계약", "제1조 목적", (Block(BODY, 2, BlockKind.TEXT),)),
    ))
    rider = Part("표준하체인수특약", PartKind.RIDER, (Article("표준하체인수특약", "제1조", (Block(RIDER, 3, BlockKind.TEXT),)),))
    return PolicyDocument((main, rider))


def _passage(text, part="주계약"):
    return Passage("p1", text, part, "제1조 목적", 2)


def test_middle_passage_grows_to_target_and_keeps_original():
    middle = BODY[400:600]
    widened = PassageExpander(_doc(), 500).expand(_passage(middle))
    assert len(widened.text) == 500
    assert middle in widened.text and widened.text in BODY
    assert (widened.id, widened.part_name, widened.page) == ("p1", "주계약", 2)


def test_passage_at_part_start_grows_forward_only():
    head = BODY[:150]
    widened = PassageExpander(_doc(), 500).expand(_passage(head))
    assert widened.text.startswith(head) and len(widened.text) == 500
    assert "목차 줄" not in widened.text


def test_never_crosses_into_another_part():
    tail = RIDER[-100:]
    widened = PassageExpander(_doc(), 500).expand(_passage(tail, "표준하체인수특약"))
    assert widened.text.endswith(tail) and "보험금 지급 조건" not in widened.text
    assert len(widened.text) <= 500


def test_unknown_or_long_passage_is_unchanged():
    expander = PassageExpander(_doc(), 500)
    stranger = _passage("약관 어디에도 없는 글")
    assert expander.expand(stranger) == stranger
    long_ = _passage(BODY[:500])
    assert expander.expand(long_) == long_


def test_before_ratio_shifts_expansion_forward():
    middle = BODY[400:600]
    widened = PassageExpander(_doc(), 500, before_ratio=0.2).expand(_passage(middle))
    start = BODY.index(widened.text)
    assert len(widened.text) == 500 and middle in widened.text
    assert 400 - start == 60  # 늘린 300자 중 앞쪽 20%


def test_before_ratio_must_be_between_zero_and_one():
    import pytest
    with pytest.raises(ValueError):
        PassageExpander(_doc(), 500, before_ratio=1.5)
