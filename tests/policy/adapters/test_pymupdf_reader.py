"""실제 policy.pdf로 읽기 어댑터와 구조 해석을 함께 확인한다(통합 테스트)."""
from pathlib import Path

import pytest

from policy_rag.policy.adapters.pymupdf_reader import PyMuPdfReader
from policy_rag.policy.domain.model import BlockKind, PartKind
from policy_rag.policy.domain.services import StructureInterpreter

PDF = Path(__file__).resolve().parents[3] / "data" / "raw" / "policy.pdf"
EXPECTED_RIDERS = [
    "보철치료보장특약A10(무배당, 갱신형)",
    "크라운치료보장특약A10(무배당, 갱신형)",
    "특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)",
    "보험금 대리청구 지정서비스특약Ⅱ",
    "신한단체취급보험료할인특약Ⅱ",
    "장애인전용보험전환특약",
    "특정신체부위·질병보장제한부 인수특약",
    "표준하체인수특약",
]

pytestmark = pytest.mark.skipif(not PDF.exists(), reason="대회 PDF가 없다")


@pytest.fixture(scope="module")
def document():
    reader = PyMuPdfReader()
    return StructureInterpreter().interpret(reader.read_lines(str(PDF)), reader.read_outline(str(PDF)))


def _blocks(document):
    return [b for p in document.parts for a in p.articles for b in a.blocks]


def test_reader_returns_lines_from_all_pages():
    lines = PyMuPdfReader().read_lines(str(PDF))
    assert len({ln.page for ln in lines}) >= 280
    assert {ln.page for ln in lines} <= set(range(1, 295))
    assert all("\x01" not in ln.text for ln in lines)


def test_riders_match_pdf_outline(document):
    assert [p.name for p in document.riders()] == EXPECTED_RIDERS


def test_main_contract_and_appendices_exist(document):
    kinds = {p.name: p.kind for p in document.parts}
    assert kinds["주계약"] is PartKind.MAIN
    assert sum(1 for k in kinds.values() if k is PartKind.APPENDIX) == 4


def test_running_footers_removed(document):
    assert not any("SHINHAN LIFE" in b.text for b in _blocks(document))


def test_toc_blocks_found_and_body_text_large(document):
    blocks = _blocks(document)
    assert any(b.kind is BlockKind.TOC for b in blocks)
    assert sum(len(b.text) for b in blocks if b.kind is not BlockKind.TOC) >= 200_000


def test_every_rider_has_article_one(document):
    for rider in document.riders():
        assert any(a.title.startswith("제1조") for a in rider.articles), rider.name


def test_main_contract_has_payment_article(document):
    titles = [a.title for a in document.part("주계약").articles]
    assert "제3조 보험금의 지급사유" in titles


def test_cells_mode_reads_table_rows_whole():
    from policy_rag.shared.domain.text import normalize
    lines = [ln for ln in PyMuPdfReader(table_mode="cells").read_lines(str(PDF)) if ln.page == 179]
    rows = [ln for ln in lines if ln.table_row]
    assert any("특정임플란트치조골이식술치료보험금" in normalize(r.text) and "특약보험가입금액의1" in normalize(r.text)
               for r in rows)
    assert not any(ln.text.strip().startswith("터 2년 미만에") for ln in lines if not ln.table_row)


def test_lines_mode_is_default_and_has_no_table_rows():
    assert not any(ln.table_row for ln in PyMuPdfReader().read_lines(str(PDF)) if ln.page == 179)
