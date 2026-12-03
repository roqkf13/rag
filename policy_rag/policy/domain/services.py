"""약관 컨텍스트의 도메인 서비스: PDF 줄을 약관 구조로 해석한다.

판단 근거(2026-12-01 policy.pdf 관찰):
- 쪽 아래 띠(높이의 94% 아래)에 쪽 번호·문서 코드·「SHINHAN LIFE」·특약명이 반복된다.
- 본문 조항 제목은 왼쪽 여백(x≈42)에 「제N조  제목」, 목차 항목은 x≥53이라 위치로 가른다.
- 별첨1 법령 제목은 왼쪽 여백에 「N. 법령명 제N조(…)」, 큰 제목은 글자 크기 17 이상이다.
- 표는 같은 높이에 칸이 여러 개 놓인 줄이다.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from policy_rag.policy.domain.model import (
    MAIN_PART_NAME,
    Article,
    Block,
    BlockKind,
    OutlineEntry,
    Part,
    PartKind,
    Passage,
    PolicyDocument,
    RawLine,
    SegmentationPolicy,
)
from policy_rag.shared.domain.text import normalize

FOOTER_BAND_RATIO = 0.94  # 쪽 높이의 이 비율 아래는 꼬리말 띠
RUNNING_FOOTER_MIN_PAGES = 3  # 꼬리말 띠에서 이만큼의 쪽에 반복되면 꼬리말
HEADING_MAX_X0 = 50.0  # 조항 제목이 시작하는 왼쪽 여백 한계
NUMBERED_HEADING_MIN_SIZE = 12.5  # 「N. 제목」 소제목(별첨 법령·장해분류표)의 최소 글자 크기
TITLE_MIN_SIZE = 17.0  # 큰 제목의 최소 글자 크기
ROW_TOLERANCE = 0.5  # 줄 높이 대비 같은 행으로 볼 세로 중심 차이
CELL_GAP_RATIO = 1.0  # 글자 크기 대비 이보다 넓게 떨어지면 다른 칸
TABLE_CELL_SEPARATOR = " | "

FRONT_MATTER_NAME = "표지·안내문"
TOC_NAMES = frozenset({"목차", "약관목차"})

ARTICLE_HEADING = re.compile(r"^제\s*\d+\s*조(의\s*\d+)?(?=[\s(\[]|$)")
NUMBERED_HEADING = re.compile(r"^\d+\.\s")
MAIN_OUTLINE = re.compile(r"^(제\s*\d+\s*관|\[부표\s*\d+\])")
APPENDIX_OUTLINE = re.compile(r"^\[별첨")
TOC_ENTRY = re.compile(r"^(제\s*\d+\s*(관|조)|\[(부표|별첨)|\d+\.\s)")
ENUMERATOR = re.compile(
    r"^(\d+(\.\d+)*[.)]\s|[가-힣][.)]\s|\(\d+\)|\([가-힣]\)|[①-⑳]|[※\-–•·○●□■▶◆◇*<\[【])"
)
DIGITS_ONLY = re.compile(r"^[\d\s\-–]+$")


@dataclass(frozen=True)
class _Row:
    """같은 높이에 놓인 칸들(왼쪽부터)."""

    page: int
    cells: tuple[RawLine, ...]

    @property
    def first(self) -> RawLine:
        return self.cells[0]

    @property
    def is_title(self) -> bool:
        return all(cell.size >= TITLE_MIN_SIZE for cell in self.cells)

    @property
    def is_table(self) -> bool:
        return self.first.table_row or (len(self.cells) > 1 and not self.is_title)

    @property
    def text(self) -> str:
        if self.first.table_row:
            return self.first.text
        if self.is_table:
            return TABLE_CELL_SEPARATOR.join(cell.text.strip() for cell in self.cells)
        if len(self.cells) > 1:
            return " ".join(cell.text.strip() for cell in self.cells)
        return self.first.text


class StructureInterpreter:
    """RawLine과 북마크에서 약관 구조(부·조항·블록)를 해석한다.

    numbered_heading_max_x0: 「N. 제목」 소제목으로 볼 왼쪽 여백 한계(기본 50 — 별첨1 「7.」은 x≈55라 60이어야 잡힌다).
    """

    def __init__(self, numbered_heading_max_x0: float = HEADING_MAX_X0) -> None:
        self._numbered_heading_max_x0 = numbered_heading_max_x0

    def interpret(self, lines: Sequence[RawLine], outline: Sequence[OutlineEntry]) -> PolicyDocument:
        rows = _group_rows(_drop_running_footers(lines))
        part_map = _PartMap(outline)
        builder = _DocumentBuilder(self._numbered_heading_max_x0)
        for row in rows:
            name, kind = part_map.locate(row.page)
            builder.add(name, kind, row)
        return builder.build()


def _drop_running_footers(lines: Sequence[RawLine]) -> list[RawLine]:
    in_band = [line for line in lines if line.y0 >= line.page_height * FOOTER_BAND_RATIO]
    pages_by_text: dict[str, set[int]] = defaultdict(set)
    for line in in_band:
        pages_by_text[_digit_mask(line.text)].add(line.page)

    def is_running(line: RawLine) -> bool:
        text = line.text.strip()
        return bool(DIGITS_ONLY.match(text)) or len(pages_by_text[_digit_mask(text)]) >= RUNNING_FOOTER_MIN_PAGES

    banded = set(map(id, in_band))
    return [line for line in lines if line.text.strip() and not (id(line) in banded and is_running(line))]


def _digit_mask(text: str) -> str:
    return re.sub(r"\d", "#", text.strip())


def _group_rows(lines: Sequence[RawLine]) -> list[_Row]:
    by_page: dict[int, list[RawLine]] = defaultdict(list)
    for line in lines:
        by_page[line.page].append(line)
    rows: list[_Row] = []
    for page in sorted(by_page):
        current: list[RawLine] = []
        for line in sorted(by_page[page], key=lambda ln: (ln.y0, ln.x0)):
            if line.table_row:
                if current:
                    rows.append(_make_row(page, current))
                    current = []
                rows.append(_Row(page, (line,)))
                continue
            if current and not _same_row(current[0], line):
                rows.append(_make_row(page, current))
                current = []
            current.append(line)
        if current:
            rows.append(_make_row(page, current))
    return rows


def _same_row(anchor: RawLine, line: RawLine) -> bool:
    return abs(anchor.y_center - line.y_center) <= ROW_TOLERANCE * min(anchor.height, line.height)


def _make_row(page: int, lines: list[RawLine]) -> _Row:
    cells: list[RawLine] = []
    for line in sorted(lines, key=lambda ln: ln.x0):
        if cells and line.x0 - cells[-1].x1 < CELL_GAP_RATIO * line.size:
            cells[-1] = _merge(cells[-1], line)
        else:
            cells.append(line)
    return _Row(page, tuple(cells))


def _merge(left: RawLine, right: RawLine) -> RawLine:
    return RawLine(page=left.page, text=left.text + right.text, x0=left.x0, x1=right.x1,
                   y0=min(left.y0, right.y0), y1=max(left.y1, right.y1),
                   size=max(left.size, right.size), page_height=left.page_height)


class _PartMap:
    """쪽 번호 → (부 이름, 종류). 북마크 시작 쪽 기준, 첫 북마크 앞은 앞부분."""

    def __init__(self, outline: Sequence[OutlineEntry]) -> None:
        self._starts = sorted(((entry.page, _classify(entry.title)) for entry in outline), key=lambda e: e[0])

    def locate(self, page: int) -> tuple[str, PartKind]:
        located = (FRONT_MATTER_NAME, PartKind.GUIDE)
        for start, part in self._starts:
            if start > page:
                break
            located = part
        return located


def _classify(title: str) -> tuple[str, PartKind]:
    title = " ".join(title.split())
    if normalize(title) in TOC_NAMES:
        return "목차", PartKind.GUIDE
    if "특약" in title:
        return title, PartKind.RIDER
    if MAIN_OUTLINE.match(title):
        return MAIN_PART_NAME, PartKind.MAIN
    if APPENDIX_OUTLINE.match(title):
        return title, PartKind.APPENDIX
    return title, PartKind.GUIDE


def _heading_title(row: _Row, numbered_max_x0: float = HEADING_MAX_X0) -> str | None:
    if row.is_table:
        return None
    line = row.first
    text = row.text.strip()
    at_margin = line.x0 < HEADING_MAX_X0
    if at_margin and ARTICLE_HEADING.match(text):
        return " ".join(text.split())
    if line.x0 < numbered_max_x0 and line.size >= NUMBERED_HEADING_MIN_SIZE and NUMBERED_HEADING.match(text):
        return " ".join(text.split())
    if row.is_title and normalize(text) not in TOC_NAMES:
        return " ".join(text.split())
    return None


def _is_toc_title(row: _Row) -> bool:
    return row.is_title and normalize(row.text) in TOC_NAMES


@dataclass
class _ArticleDraft:
    part_name: str
    title: str
    rows: list[tuple[_Row, BlockKind, bool]] = field(default_factory=list)

    def build(self) -> Article:
        blocks: list[Block] = []
        group: list[tuple[_Row, bool]] = []
        group_key: tuple[int, BlockKind] | None = None
        for row, kind, is_heading in self.rows:
            key = (row.page, kind)
            if group and key != group_key:
                blocks.extend(_block(group, *group_key))
                group = []
            group.append((row, is_heading))
            group_key = key
        if group and group_key:
            blocks.extend(_block(group, *group_key))
        return Article(self.part_name, self.title, tuple(blocks))


def _block(rows: list[tuple[_Row, bool]], page: int, kind: BlockKind) -> list[Block]:
    if kind is BlockKind.TEXT:
        text = _join_text_rows(rows)
    else:
        text = "\n".join(row.text.strip() for row, _ in rows)
    return [Block(text=text, page=page, kind=kind)] if text.strip() else []


def _join_text_rows(rows: list[tuple[_Row, bool]]) -> str:
    """줄을 이어 붙인다: 제목 다음·목록 기호는 새 줄, 앞 줄 끝에 공백이 있으면 띄어 쓰고, 없으면 붙인다."""
    out = ""
    after_heading = False
    for row, is_heading in rows:
        raw = row.text
        stripped = raw.strip()
        if not out:
            out = stripped
        elif after_heading or is_heading or ENUMERATOR.match(stripped):
            out = out.rstrip() + "\n" + stripped
        elif out.endswith((" ", "\t")):
            out = out.rstrip() + " " + stripped
        else:
            out = out + stripped
        if raw.endswith((" ", "\t")) and not is_heading:
            out += " "
        after_heading = is_heading
    return out.strip()


class _DocumentBuilder:
    """행을 차례로 받아 부·조항을 만든다. 목차 상태를 기억한다."""

    def __init__(self, numbered_max_x0: float = HEADING_MAX_X0) -> None:
        self._numbered_max_x0 = numbered_max_x0
        self._parts: dict[str, tuple[PartKind, list[_ArticleDraft]]] = {}
        self._in_toc = False
        self._last: tuple[str, int] | None = None

    def add(self, part_name: str, kind: PartKind, row: _Row) -> None:
        self._track_toc(part_name, row)
        articles = self._parts.setdefault(part_name, (kind, []))[1]
        title = None if self._in_toc else _heading_title(row, self._numbered_max_x0)
        if title is not None or not articles:
            articles.append(_ArticleDraft(part_name, title or ""))
        block_kind = self._block_kind(part_name, row)
        articles[-1].rows.append((row, block_kind, title is not None))
        self._last = (part_name, row.page)

    def _track_toc(self, part_name: str, row: _Row) -> None:
        if self._last is None or self._last[0] != part_name:
            self._in_toc = False
        elif self._in_toc and self._last[1] != row.page and not self._looks_like_toc(row):
            self._in_toc = False
        if _is_toc_title(row):
            self._in_toc = True
        elif self._in_toc and _heading_title(row, self._numbered_max_x0) is not None and not self._looks_like_toc(row):
            self._in_toc = False

    @staticmethod
    def _looks_like_toc(row: _Row) -> bool:
        return bool(TOC_ENTRY.match(row.text.strip())) and row.first.x0 >= HEADING_MAX_X0

    def _block_kind(self, part_name: str, row: _Row) -> BlockKind:
        if self._in_toc or normalize(part_name) in TOC_NAMES:
            return BlockKind.TOC
        return BlockKind.TABLE if row.is_table else BlockKind.TEXT

    def build(self) -> PolicyDocument:
        return PolicyDocument(tuple(
            Part(name, kind, tuple(draft.build() for draft in drafts))
            for name, (kind, drafts) in self._parts.items()
        ))


SENTENCE_BOUNDARY = re.compile(r"(?<=[.?!])(?=\s)")
TITLE_JOINER = " · "


@dataclass(frozen=True)
class _Piece:
    """분할 최소 단위: 앞 구분자(줄바꿈 또는 없음)와 글, 조항 텍스트 안의 시작 위치."""

    sep: str
    text: str
    offset: int


@dataclass
class _Unit:
    title: str
    text: str
    page: int
    whole: bool  # 조항 하나를 통째로 담았는가(합치기 대상)


class PassageSegmenter:
    """약관을 조항 단위 패시지로 나눈다.

    - 목차 블록은 뺀다.
    - 조항이 max_len 이하면 통째로, 넘으면 줄·문장 경계에서 자르고 overlap만큼 겹친다.
    - min_len보다 짧은 조항은 같은 부의 이웃 조항과 max_len 안에서 합친다.
    """

    def segment(self, document: PolicyDocument, policy: SegmentationPolicy) -> list[Passage]:
        passages: list[Passage] = []
        for part in document.parts:
            if policy.mode == "page":
                units = _page_units(part, policy)
            else:
                units = _merge_short([u for a in part.articles for u in _article_units(a, policy)], policy)
            for unit in units:
                passages.append(Passage(id=f"p{len(passages):05d}", text=unit.text, part_name=part.name,
                                        article_title=unit.title, page=unit.page))
        return passages


def _page_units(part: Part, policy: SegmentationPolicy) -> list[_Unit]:
    """쪽마다 본문을 모아 창으로 자른다(조항 경계 무시)."""
    pages: dict[int, list[str]] = {}
    for article in part.articles:
        for block in article.blocks:
            if block.kind is not BlockKind.TOC:
                pages.setdefault(block.page, []).append(block.text)
    units: list[_Unit] = []
    for page, texts in pages.items():
        text = "\n".join(texts)
        windows = [(text, 0)] if len(text) <= policy.max_len else _windows(_pieces(text, policy), policy)
        units.extend(_Unit("", window, page, whole=False) for window, _ in windows)
    return units


def _article_units(article: Article, policy: SegmentationPolicy) -> list[_Unit]:
    blocks = [block for block in article.blocks if block.kind is not BlockKind.TOC]
    if not blocks:
        return []
    starts, text = [], ""
    for block in blocks:
        text += "\n" if text else ""
        starts.append((len(text), block.page))
        text += block.text

    def page_at(offset: int) -> int:
        return [page for start, page in starts if start <= offset][-1]

    if len(text) <= policy.max_len:
        return [_Unit(article.title, text, blocks[0].page, whole=True)]
    return [_Unit(article.title, window, page_at(offset), whole=False)
            for window, offset in _windows(_pieces(text, policy), policy)]


def _pieces(text: str, policy: SegmentationPolicy) -> list[_Piece]:
    pieces: list[_Piece] = []
    offset = 0
    for line_number, line in enumerate(text.split("\n")):
        if line_number:
            offset += 1
        sep = "\n" if line_number else ""
        for fragment in _fragments(line, policy):
            if fragment:
                pieces.append(_Piece(sep, fragment, offset))
                sep = ""
            offset += len(fragment)
    return pieces


def _fragments(line: str, policy: SegmentationPolicy) -> list[str]:
    if len(line) <= policy.max_len:
        return [line]
    fragments: list[str] = []
    for sentence in SENTENCE_BOUNDARY.split(line):
        if len(sentence) <= policy.max_len:
            fragments.append(sentence)
        else:
            step = max(policy.overlap, 1)
            fragments.extend(sentence[i : i + step] for i in range(0, len(sentence), step))
    return fragments


def _windows(pieces: list[_Piece], policy: SegmentationPolicy) -> list[tuple[str, int]]:
    windows: list[tuple[str, int]] = []
    start = 0
    while start < len(pieces):
        end, length = start, 0
        while end < len(pieces):
            added = len(pieces[end].text) + (len(pieces[end].sep) if end > start else 0)
            if length + added > policy.max_len:
                break
            length += added
            end += 1
        text = pieces[start].text + "".join(p.sep + p.text for p in pieces[start + 1 : end])
        windows.append((text, pieces[start].offset))
        if end >= len(pieces):
            break
        back, overlap = end, 0
        while back - 1 > start and overlap + len(pieces[back - 1].text) + len(pieces[back - 1].sep) <= policy.overlap:
            back -= 1
            overlap += len(pieces[back].text) + len(pieces[back].sep)
        start = back
    return windows


def _merge_short(units: list[_Unit], policy: SegmentationPolicy) -> list[_Unit]:
    merged: list[_Unit] = []
    for unit in units:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.whole
            and unit.whole
            and (len(previous.text) < policy.min_len or len(unit.text) < policy.min_len)
            and len(previous.text) + 1 + len(unit.text) <= policy.max_len
        ):
            titles = [t for t in (previous.title, unit.title) if t]
            merged[-1] = _Unit(TITLE_JOINER.join(titles), previous.text + "\n" + unit.text, previous.page, whole=True)
        else:
            merged.append(unit)
    return merged


class PassageExpander:
    """고른 패시지를 같은 부의 앞뒤 원문으로 target_len까지 넓힌다(원래 글은 그대로 포함 — 근거 포함률은 줄지 않는다).

    부의 본문(목차 제외)을 분할할 때와 같은 방식으로 이어 붙여, 그 안에서 패시지 위치를 찾고 앞뒤로 늘린다(기본 반반).
    한쪽 끝에 닿으면 남은 몫을 반대쪽에 준다. 부를 넘지 않는다. 위치를 못 찾거나 이미 길면 그대로 둔다.
    """

    def __init__(self, document: PolicyDocument, target_len: int, before_ratio: float = 0.5) -> None:
        if not 0.0 <= before_ratio <= 1.0:
            raise ValueError(f"before_ratio={before_ratio}는 0~1")
        self._target_len = target_len
        self._before_ratio = before_ratio  # 늘릴 몫 중 앞쪽에 붙일 비율(나머지는 뒤쪽)
        self._part_texts = {part.name: _part_body(part) for part in document.parts}

    def expand(self, passage: Passage) -> Passage:
        body = self._part_texts.get(passage.part_name, "")
        start = body.find(passage.text)
        budget = self._target_len - len(passage.text)
        if start < 0 or budget <= 0:
            return passage
        end = start + len(passage.text)
        before = min(int(budget * self._before_ratio), start)
        after = min(budget - before, len(body) - end)
        before = min(budget - after, start)
        return Passage(id=passage.id, text=body[start - before : end + after], part_name=passage.part_name,
                       article_title=passage.article_title, page=passage.page)


def _part_body(part: Part) -> str:
    texts = []
    for article in part.articles:
        body = "\n".join(block.text for block in article.blocks if block.kind is not BlockKind.TOC)
        if body:
            texts.append(body)
    return "\n".join(texts)
