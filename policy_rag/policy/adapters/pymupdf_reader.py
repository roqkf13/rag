"""드리븐 어댑터(ACL): PyMuPDF의 dict 출력을 RawLine·OutlineEntry로 번역한다. 해석 규칙은 두지 않는다.

table_mode="cells"면 PyMuPDF 표 인식(`find_tables`)으로 표를 칸 단위로 읽어 한 행을 RawLine 하나(table_row)로 넘기고,
그 표 영역 안의 줄은 넘기지 않는다(칸 안 줄바꿈 때문에 행끼리 섞이는 것을 막는다).
"""
import re

import pymupdf

from policy_rag.policy.domain.model import OutlineEntry, RawLine

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
TABLE_MODES = ("lines", "cells")
TABLE_CELL_SEPARATOR = " | "
DEFAULT_TABLE_FONT_SIZE = 12.0


class PyMuPdfReader:
    def __init__(self, table_mode: str = "lines") -> None:
        if table_mode not in TABLE_MODES:
            raise ValueError(f"table_mode={table_mode!r}는 {TABLE_MODES} 중 하나")
        self._table_mode = table_mode

    def read_lines(self, path: str) -> list[RawLine]:
        lines: list[RawLine] = []
        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, 1):
                height = page.rect.height
                tables = page.find_tables().tables if self._table_mode == "cells" else []
                areas = [pymupdf.Rect(table.bbox) for table in tables]
                page_lines = [raw for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
                              if (raw := _to_raw_line(page_number, height, line)) is not None]
                lines.extend(raw for raw in page_lines if not _inside_any(raw, areas))
                for table, area in zip(tables, areas):
                    size = _font_size_inside(page_lines, area)
                    lines.extend(_table_rows(page_number, height, table, size))
        return lines

    def read_outline(self, path: str) -> list[OutlineEntry]:
        with pymupdf.open(path) as document:
            return [OutlineEntry(title=title.strip(), page=page) for _level, title, page in document.get_toc()]


def _to_raw_line(page_number: int, page_height: float, line: dict) -> RawLine | None:
    spans = line["spans"]
    text = CONTROL_CHARS.sub(" ", "".join(span["text"] for span in spans))
    if not text.strip():
        return None
    x0, y0, x1, y1 = line["bbox"]
    return RawLine(page=page_number, text=text, x0=x0, x1=x1, y0=y0, y1=y1,
                   size=max(span["size"] for span in spans), page_height=page_height)


def _inside_any(line: RawLine, areas: list) -> bool:
    center = pymupdf.Point((line.x0 + line.x1) / 2, line.y_center)
    return any(area.contains(center) for area in areas)


def _font_size_inside(lines: list[RawLine], area) -> float:
    sizes = sorted(line.size for line in lines if _inside_any(line, [area]))
    return sizes[len(sizes) // 2] if sizes else DEFAULT_TABLE_FONT_SIZE


def _table_rows(page_number: int, page_height: float, table, size: float) -> list[RawLine]:
    rows: list[RawLine] = []
    for cells, row in zip(table.extract(), table.rows):
        texts = [CONTROL_CHARS.sub(" ", (cell or "").replace("\n", "")).strip() for cell in cells]
        texts = [text for text in texts if text]
        if not texts:
            continue
        x0, y0, x1, y1 = row.bbox
        rows.append(RawLine(page=page_number, text=TABLE_CELL_SEPARATOR.join(texts), x0=x0, x1=x1, y0=y0, y1=y1,
                            size=size, page_height=page_height, table_row=True))
    return rows
