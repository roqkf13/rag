import pytest

from policy_rag.policy.domain.model import (
    Article,
    Block,
    BlockKind,
    OutlineEntry,
    Part,
    PartKind,
    PolicyDocument,
)
from policy_rag.policy.domain.services import StructureInterpreter
from policy_rag.shared.domain.text import normalize
from tests.policy.domain.fakes import footers, heading, line

MAIN_OUTLINE = [OutlineEntry("제1관 목적 및 용어의 정의", 1)]


def _interpret(lines, outline=MAIN_OUTLINE) -> PolicyDocument:
    return StructureInterpreter().interpret(lines, outline)


def _all_text(doc: PolicyDocument) -> str:
    return "\n".join(b.text for p in doc.parts for a in p.articles for b in a.blocks)


def test_running_footers_are_removed():
    lines = []
    for page in (1, 2, 3):
        lines += [line(page, 100, f"본문 {page}쪽 내용입니다."), *footers(page)]
    text = _all_text(_interpret(lines))
    assert "SHINHAN LIFE" not in text
    assert "221215" not in text
    assert "본문 2쪽 내용입니다." in text
    assert "\n2\n" not in f"\n{text}\n"


def test_unique_bottom_note_is_kept():
    lines = [line(1, 100, "본문"), line(1, 800, "※ 약관 요약서는 모든 특약을 기준으로 작성되었습니다.")]
    lines += [*footers(1), *footers(2), *footers(3)]
    assert "※ 약관 요약서는" in _all_text(_interpret(lines))


def test_article_spans_pages_joined():
    lines = [
        heading(1, 100, "제3조  보험금의 지급사유"),
        line(1, 130, "회사는 다음 중 어느 하나에 해당하는 사유가 "),
        line(2, 70, "발생한 경우 보험금을 지급합니다."),
        heading(2, 120, "제4조  보험금 지급에 관한 세부규정"),
        line(2, 150, "① 세부 내용입니다."),
    ]
    articles = _interpret(lines).part("주계약").articles
    assert [a.title for a in articles] == ["제3조 보험금의 지급사유", "제4조 보험금 지급에 관한 세부규정"]
    assert [b.page for b in articles[0].blocks] == [1, 2]
    assert normalize("사유가 발생한 경우") in normalize(articles[0].text)


def test_rider_outline_entry_starts_rider_part():
    outline = [OutlineEntry("제1관 목적", 1), OutlineEntry("보철치료보장특약A10(무배당, 갱신형)", 2)]
    lines = [heading(1, 100, "제1조  목적"), line(1, 130, "주계약 내용"),
             heading(2, 100, "제1조  목적"), line(2, 130, "특약 내용")]
    doc = _interpret(lines, outline)
    rider = doc.part("보철치료보장특약A10(무배당, 갱신형)")
    assert rider.kind is PartKind.RIDER
    assert [p.name for p in doc.riders()] == [rider.name]
    assert "특약 내용" in rider.articles[0].text
    assert "특약 내용" not in doc.part("주계약").articles[0].text


def test_outline_kinds_for_main_appendix_and_guide():
    outline = [OutlineEntry("약관 요약서", 1), OutlineEntry("제1관 목적", 2), OutlineEntry("[부표1] 보험금 지급기준표", 3),
               OutlineEntry("[별첨1] 약관 내용 중 법 관련 인용 조문", 4)]
    lines = [line(p, 100, f"{p}쪽 내용") for p in (1, 2, 3, 4)]
    doc = _interpret(lines, outline)
    assert [(p.name, p.kind) for p in doc.parts] == [
        ("약관 요약서", PartKind.GUIDE),
        ("주계약", PartKind.MAIN),
        ("[별첨1] 약관 내용 중 법 관련 인용 조문", PartKind.APPENDIX),
    ]
    assert "3쪽 내용" in doc.part("주계약").articles[-1].text


def test_pages_before_first_outline_entry_form_front_matter():
    outline = [OutlineEntry("제1관 목적", 2)]
    doc = _interpret([line(1, 100, "고객 권리 안내문"), line(2, 100, "본문")], outline)
    assert doc.parts[0].kind is PartKind.GUIDE
    assert "고객 권리 안내문" in doc.parts[0].articles[0].text


def test_duplicate_part_name_rejected():
    part = Part(name="주계약", kind=PartKind.MAIN, articles=())
    with pytest.raises(ValueError):
        PolicyDocument(parts=(part, part))


def test_block_rejects_invalid_page_and_blank_text():
    with pytest.raises(ValueError):
        Block(text="내용", page=0, kind=BlockKind.TEXT)
    with pytest.raises(ValueError):
        Block(text="  ", page=1, kind=BlockKind.TEXT)


def test_table_row_cells_joined_left_to_right():
    lines = [line(1, 200, "K42", x=190, size=12.0), line(1, 201, "배꼽탈장", x=80, size=12.0)]
    blocks = _interpret(lines).part("주계약").articles[0].blocks
    assert blocks[0].kind is BlockKind.TABLE
    assert blocks[0].text == "배꼽탈장 | K42"


def test_toc_page_is_marked_and_creates_no_articles():
    outline = [OutlineEntry("보철치료보장특약A10(무배당, 갱신형)", 1)]
    lines = [
        line(1, 74, "약 관 목 차", x=250, size=18.0),
        line(1, 134, "제1관  목적 및 용어의 정의", x=53, size=14.7),
        line(1, 158, "제1조  목적", x=62, size=13.6),
        line(2, 88, "제5관  보험료의 납입", x=53, size=14.7),
        line(2, 112, "제18조 보험료의 납입 및 특약의 보장개시", x=62, size=13.6),
        line(3, 126, "보철치료보장특약A10(무배당, 갱신형)", x=150, size=18.0),
        heading(3, 259, "제1조  목적"),
        line(3, 283, "이 특약은 위험을 보장합니다."),
    ]
    part = _interpret(lines, outline).part("보철치료보장특약A10(무배당, 갱신형)")
    toc_pages = {b.page for a in part.articles for b in a.blocks if b.kind is BlockKind.TOC}
    assert toc_pages == {1, 2}
    assert [a.title for a in part.articles if a.title.startswith("제1조")] == ["제1조 목적"]


def test_outline_toc_part_is_all_toc():
    outline = [OutlineEntry("목차", 1), OutlineEntry("제1관 목적", 2)]
    doc = _interpret([line(1, 100, "약관 가이드북"), line(2, 100, "본문")], outline)
    assert {b.kind for a in doc.part("목차").articles for b in a.blocks} == {BlockKind.TOC}


def test_wrapped_line_joined_without_space_when_word_breaks():
    lines = [line(1, 100, "계약자(이하 “계약자”라 합니"), line(1, 122, "다)와 회사 사이에 ")
             , line(1, 144, "체결됩니다.")]
    assert _interpret(lines).part("주계약").articles[0].text == "계약자(이하 “계약자”라 합니다)와 회사 사이에 체결됩니다."


def test_enumerated_line_starts_new_line():
    lines = [line(1, 100, "1. 계약관계 관련 용어", x=108), line(1, 122, "가. 계약자 : 보험료를 납입할 ", x=128),
             line(1, 144, "사람을 말합니다.", x=151), line(1, 166, "② 두 번째 항입니다.", x=89)]
    text = _interpret(lines).part("주계약").articles[0].text
    assert text == "1. 계약관계 관련 용어\n가. 계약자 : 보험료를 납입할 사람을 말합니다.\n② 두 번째 항입니다."


def test_lines_are_ordered_by_position_not_input_order():
    lines = [line(1, 300, "둘째 문단."), heading(1, 100, "제1조  목적"), line(1, 130, "첫째 문단.")]
    article = _interpret(lines).part("주계약").articles[0]
    assert article.title == "제1조 목적"
    assert article.text.index("첫째") < article.text.index("둘째")


def test_article_text_joins_blocks():
    article = Article(part_name="주계약", title="제1조 목적",
                      blocks=(Block("가", 1, BlockKind.TEXT), Block("나", 2, BlockKind.TEXT)))
    assert article.text == "가\n나"


def test_heading_line_ends_with_newline():
    lines = [heading(1, 100, "제3조  보험금의 지급사유"), line(1, 130, "회사는 보험금을 지급합니다.")]
    text = _interpret(lines).part("주계약").articles[0].text
    assert text.splitlines() == ["제3조  보험금의 지급사유", "회사는 보험금을 지급합니다."]


def test_title_sized_cells_on_one_row_form_heading_not_table():
    lines = [heading(1, 100, "제8조  준용"), line(1, 130, "주계약을 따릅니다."),
             line(2, 60, "부표1｜", x=42, size=22.1), line(2, 62, "특정신체부위분류표", x=200, size=19.9),
             line(2, 120, "1 | 위", size=12.0)]
    articles = _interpret(lines).part("주계약").articles
    assert [a.title for a in articles] == ["제8조 준용", "부표1｜ 특정신체부위분류표"]
    assert articles[1].blocks[0].kind is BlockKind.TEXT


def test_numbered_section_heading_in_appendix_table():
    lines = [line(1, 184, "1. 장해의 정의", x=42, size=12.6), line(1, 205, "1) ‘장해’라 함은 ...", x=53, size=11.7),
             line(1, 277, "2. 귀의 장해", x=42, size=12.6), line(1, 298, "가. 장해의 분류", x=42, size=11.7)]
    articles = _interpret(lines).part("주계약").articles
    assert [a.title for a in articles] == ["1. 장해의 정의", "2. 귀의 장해"]


def test_table_row_line_from_reader_becomes_its_own_table_row():
    from dataclasses import replace
    row = replace(line(1, 200, "구분 | 지급사유 | 지급금액", x=60, size=12.0), table_row=True)
    beside = line(1, 201, "같은 높이의 다른 글", x=400, size=12.0)
    blocks = _interpret([row, beside]).part("주계약").articles[0].blocks
    assert blocks[0].kind is BlockKind.TABLE and blocks[0].text == "구분 | 지급사유 | 지급금액"
    assert any(b.text == "같은 높이의 다른 글" for b in blocks)


def test_numbered_heading_margin_is_configurable():
    lines = [line(1, 100, "6. 상법관련 규정", x=42, size=13.6), line(1, 130, "본문 하나", x=66, size=12.0),
             line(1, 200, "7. 전문보험계약자 관련 규정", x=55, size=13.9), line(1, 230, "본문 둘", x=66, size=12.0)]
    default = StructureInterpreter().interpret(lines, MAIN_OUTLINE).part("주계약").articles
    wider = StructureInterpreter(numbered_heading_max_x0=60.0).interpret(lines, MAIN_OUTLINE).part("주계약").articles
    assert [a.title for a in default] == ["6. 상법관련 규정"]
    assert [a.title for a in wider] == ["6. 상법관련 규정", "7. 전문보험계약자 관련 규정"]
