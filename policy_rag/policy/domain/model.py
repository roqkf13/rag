"""약관 컨텍스트의 도메인 모델.

약관(PolicyDocument) ─ 부(Part: 주계약·특약·별첨·안내) ─ 조항(Article) ─ 본문 조각(Block).
PDF에서 읽은 줄(RawLine)과 북마크(OutlineEntry)는 어댑터가 넘겨 주는 번역 결과다.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from policy_rag.shared.domain.contest_rules import MAX_PASSAGE_CHARS

MAIN_PART_NAME = "주계약"  # 주계약(보통약관) 부의 이름
SEGMENTATION_MODES = ("article", "page")


class PartKind(Enum):
    MAIN = "주계약"
    RIDER = "특약"
    APPENDIX = "별첨"
    GUIDE = "안내"


class BlockKind(Enum):
    TEXT = "text"
    TABLE = "table"
    TOC = "toc"


@dataclass(frozen=True)
class RawLine:
    """PDF 한 줄(값 객체). text는 줄 끝 공백까지 원문 그대로다(단어 중간 줄바꿈 판별에 쓴다)."""

    page: int
    text: str
    x0: float
    x1: float
    y0: float
    y1: float
    size: float
    page_height: float
    table_row: bool = False  # 어댑터가 표 인식으로 칸을 이미 이어 붙인 표 한 행

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass(frozen=True)
class OutlineEntry:
    """PDF 북마크 한 항목(값 객체): 어떤 부가 몇 쪽에서 시작하는지."""

    title: str
    page: int


@dataclass(frozen=True)
class Block:
    """본문 조각(값 객체): 한 조항 안에서 같은 쪽·같은 종류의 연속된 줄."""

    text: str
    page: int
    kind: BlockKind

    def __post_init__(self) -> None:
        if self.page < 1:
            raise ValueError(f"쪽 번호는 1 이상이어야 한다: {self.page}")
        if not self.text.strip():
            raise ValueError(f"{self.page}쪽: 빈 블록")


@dataclass(frozen=True)
class Article:
    """조항(엔티티, 식별자 = (부, 조 제목)). 제목이 없으면 부의 첫머리다."""

    part_name: str
    title: str
    blocks: tuple[Block, ...]

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


@dataclass(frozen=True)
class Part:
    """부(엔티티, 식별자 = 정식 이름): 주계약·특약 하나·별첨 하나·안내 하나."""

    name: str
    kind: PartKind
    articles: tuple[Article, ...]


@dataclass(frozen=True)
class PolicyDocument:
    """약관(애그리거트 루트). 부 이름은 겹치지 않는다."""

    parts: tuple[Part, ...]

    def __post_init__(self) -> None:
        names = [part.name for part in self.parts]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"부 이름이 겹친다: {duplicates}")

    def part(self, name: str) -> Part:
        for part in self.parts:
            if part.name == name:
                return part
        raise KeyError(name)

    def part_names(self) -> tuple[str, ...]:
        return tuple(part.name for part in self.parts)

    def riders(self) -> tuple[Part, ...]:
        return tuple(part for part in self.parts if part.kind is PartKind.RIDER)


@dataclass(frozen=True)
class Passage:
    """패시지(값 객체, 공표된 언어): 제출·검색 단위. text는 PDF 원문, 출처는 부·조항·쪽."""

    id: str
    text: str
    part_name: str
    article_title: str
    page: int

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError(f"{self.id}: 빈 패시지")
        if len(self.text) > MAX_PASSAGE_CHARS:
            raise ValueError(f"{self.id}: {len(self.text)}자 > {MAX_PASSAGE_CHARS}자")

    @property
    def index_text(self) -> str:
        """색인 전용 텍스트: 부·조항 제목을 앞에 붙인다(제출 텍스트에는 붙이지 않는다)."""
        return f"{self.part_name} {self.article_title}\n{self.text}"


@dataclass(frozen=True)
class SegmentationPolicy:
    """패시지 분할 정책(값 객체)."""

    max_len: int = MAX_PASSAGE_CHARS
    min_len: int = 150
    overlap: int = 150
    mode: str = "article"  # article: 조항 단위 / page: 쪽 단위 창(베이스라인 재현용)

    def __post_init__(self) -> None:
        if self.mode not in SEGMENTATION_MODES:
            raise ValueError(f"mode={self.mode!r}는 {SEGMENTATION_MODES} 중 하나")
        if not 0 < self.max_len <= MAX_PASSAGE_CHARS:
            raise ValueError(f"max_len={self.max_len}은 1~{MAX_PASSAGE_CHARS}여야 한다")
        if not 0 <= self.min_len <= self.max_len:
            raise ValueError(f"min_len={self.min_len}은 0~max_len이어야 한다")
        if not 0 <= self.overlap < self.max_len:
            raise ValueError(f"overlap={self.overlap}은 0 이상 max_len 미만이어야 한다")
