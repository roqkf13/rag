import pytest

from policy_rag.policy.domain.model import (
    Article,
    Block,
    BlockKind,
    Part,
    PartKind,
    Passage,
    PolicyDocument,
    SegmentationPolicy,
)
from policy_rag.policy.domain.services import PassageSegmenter
from policy_rag.shared.domain.text import bigram_coverage

POLICY = SegmentationPolicy(max_len=500, min_len=150, overlap=150)


def _doc(*articles: Article, part="주계약", kind=PartKind.MAIN) -> PolicyDocument:
    return PolicyDocument((Part(part, kind, articles),))


def _article(title: str, *texts: str, kind=BlockKind.TEXT, part="주계약") -> Article:
    return Article(part, title, tuple(Block(t, i + 1, kind) for i, t in enumerate(texts)))


def _sentences(n: int, prefix: str = "문장") -> str:
    return "\n".join(f"{prefix} {i}번은 보험금 지급에 관한 내용을 설명합니다." for i in range(n))


def test_passage_rejects_too_long_and_blank_text():
    with pytest.raises(ValueError):
        Passage(id="p1", text="가" * 501, part_name="주계약", article_title="", page=1)
    with pytest.raises(ValueError):
        Passage(id="p1", text=" ", part_name="주계약", article_title="", page=1)


def test_passage_index_text_has_part_and_title_but_text_is_raw():
    passage = Passage(id="p1", text="본문", part_name="보철치료보장특약A10", article_title="제3조 지급사유", page=3)
    assert passage.index_text == "보철치료보장특약A10 제3조 지급사유\n본문"
    assert passage.text == "본문"


def test_policy_validates_values():
    with pytest.raises(ValueError):
        SegmentationPolicy(max_len=500, min_len=150, overlap=500)
    with pytest.raises(ValueError):
        SegmentationPolicy(max_len=600, min_len=150, overlap=100)


def test_short_article_kept_whole_in_one_passage():
    article = _article("제1조 목적", "제1조 목적\n" + _sentences(5))
    passages = PassageSegmenter().segment(_doc(article), POLICY)
    assert len(passages) == 1
    assert passages[0].text == article.text
    assert passages[0].article_title == "제1조 목적"
    assert passages[0].page == 1


def test_every_passage_within_limit_and_long_article_overlaps():
    article = _article("제3조 지급사유", _sentences(40))
    passages = PassageSegmenter().segment(_doc(article), POLICY)
    assert len(passages) > 1
    assert all(len(p.text) <= 500 for p in passages)
    for left, right in zip(passages, passages[1:]):
        assert left.text.splitlines()[-1] in right.text  # 겹침


def test_original_text_preserved():
    articles = (_article("제1조 목적", _sentences(3)), _article("제2조 정의", _sentences(37, "정의")),
                _article("제3조 지급", "아주 긴 한 줄 " * 120))
    passages = PassageSegmenter().segment(_doc(*articles), POLICY)
    union = "\n".join(p.text for p in passages)
    assert bigram_coverage(union, "\n".join(a.text for a in articles)) >= 0.99
    assert all(len(p.text) <= 500 for p in passages)


def test_short_articles_merged_within_part():
    articles = tuple(_article(f"제{i}조 짧은 조항", f"제{i}조 짧은 조항\n내용 {i}입니다.") for i in range(1, 6))
    passages = PassageSegmenter().segment(_doc(*articles), POLICY)
    assert len(passages) == 1
    assert all(a.text in passages[0].text for a in articles)


def test_articles_of_different_parts_never_merged():
    main = Part("주계약", PartKind.MAIN, (_article("제1조 목적", "주계약 짧은 내용"),))
    rider = Part("표준하체인수특약", PartKind.RIDER,
                 (_article("제1조 목적", "특약 짧은 내용", part="표준하체인수특약"),))
    passages = PassageSegmenter().segment(PolicyDocument((main, rider)), POLICY)
    assert [p.part_name for p in passages] == ["주계약", "표준하체인수특약"]


def test_toc_blocks_excluded():
    article = Article("주계약", "", (Block("제1조 목적\n제2조 정의", 1, BlockKind.TOC),
                                    Block("본문 내용입니다.", 2, BlockKind.TEXT)))
    passages = PassageSegmenter().segment(_doc(article), POLICY)
    assert [p.text for p in passages] == ["본문 내용입니다."]
    assert passages[0].page == 2


def test_table_rows_not_split_midrow():
    rows = [f"{i} | 특정 신체부위 명칭 {i}번 (해당 신경 포함)" for i in range(60)]
    article = _article("부표1｜ 특정신체부위분류표", "\n".join(rows), kind=BlockKind.TABLE)
    passages = PassageSegmenter().segment(_doc(article), POLICY)
    assert len(passages) > 1
    for passage in passages:
        assert set(passage.text.splitlines()) <= set(rows)


def test_passage_ids_are_unique_and_ordered():
    articles = (_article("제1조", _sentences(30)), _article("제2조", _sentences(30, "둘째")))
    ids = [p.id for p in PassageSegmenter().segment(_doc(*articles), POLICY)]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


def test_page_mode_windows_each_page_ignoring_articles():
    article_a = Article("주계약", "제1조", (Block(_sentences(3), 1, BlockKind.TEXT), Block(_sentences(30, "둘"), 2, BlockKind.TEXT)))
    article_b = Article("주계약", "제2조", (Block("같은 쪽의 다음 조항입니다.", 2, BlockKind.TEXT),))
    policy = SegmentationPolicy(max_len=500, min_len=0, overlap=100, mode="page")
    passages = PassageSegmenter().segment(_doc(article_a, article_b), policy)
    assert [p.page for p in passages][0] == 1
    assert any("같은 쪽의 다음 조항" in p.text and p.page == 2 for p in passages)
    assert all(len(p.text) <= 500 for p in passages)


def test_policy_rejects_unknown_mode():
    with pytest.raises(ValueError):
        SegmentationPolicy(mode="sentence")
