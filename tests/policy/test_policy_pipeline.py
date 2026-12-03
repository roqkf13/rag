"""실제 policy.pdf로 구조 해석 → 패시지 분할을 확인한다(통합 테스트)."""
from pathlib import Path

import pytest

from policy_rag.policy.adapters.pymupdf_reader import PyMuPdfReader
from policy_rag.policy.domain.model import BlockKind, SegmentationPolicy
from policy_rag.policy.domain.services import PassageSegmenter, StructureInterpreter
from policy_rag.shared.domain.text import bigram_coverage

PDF = Path(__file__).resolve().parents[2] / "data" / "raw" / "policy.pdf"
POLICY = SegmentationPolicy(max_len=500, min_len=150, overlap=150)
MAX_SHORT_RATIO = 0.05

pytestmark = pytest.mark.skipif(not PDF.exists(), reason="대회 PDF가 없다")


@pytest.fixture(scope="module")
def document():
    reader = PyMuPdfReader()
    return StructureInterpreter().interpret(reader.read_lines(str(PDF)), reader.read_outline(str(PDF)))


@pytest.fixture(scope="module")
def passages(document):
    return PassageSegmenter().segment(document, POLICY)


def _body(article) -> str:
    return "\n".join(b.text for b in article.blocks if b.kind is not BlockKind.TOC)


def test_all_passages_within_contest_limit(passages):
    assert all(1 <= len(p.text) <= 500 for p in passages)


def test_few_short_passages(passages):
    short = [p for p in passages if len(p.text) < POLICY.min_len]
    assert len(short) / len(passages) <= MAX_SHORT_RATIO


def test_body_text_preserved(document, passages):
    for part in document.parts:
        body = "\n".join(_body(a) for a in part.articles)
        union = "\n".join(p.text for p in passages if p.part_name == part.name)
        if body.strip():
            assert bigram_coverage(union, body) >= 0.99, part.name


def test_short_articles_whole_in_one_passage(document, passages):
    texts = {}
    for p in passages:
        texts.setdefault(p.part_name, []).append(p.text)
    for part in document.parts:
        for article in part.articles:
            body = _body(article)
            if body and len(body) <= POLICY.max_len:
                assert any(body in t for t in texts[part.name]), (part.name, article.title)
