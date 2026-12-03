"""StructureInterpreter 테스트용 가짜 RawLine 생성기."""
from policy_rag.policy.domain.model import RawLine

PAGE_HEIGHT = 842.0
BODY_X = 90.0
HEADING_X = 42.0
BODY_SIZE = 14.0
HEADING_SIZE = 15.0
FOOTER_Y = 809.0


def line(page: int, y: float, text: str, *, x: float = BODY_X, size: float = BODY_SIZE) -> RawLine:
    width = len(text) * size * 0.9
    return RawLine(page=page, text=text, x0=x, x1=x + width, y0=y, y1=y + size, size=size,
                   page_height=PAGE_HEIGHT)


def heading(page: int, y: float, text: str) -> RawLine:
    return line(page, y, text, x=HEADING_X, size=HEADING_SIZE)


def footers(page: int) -> list[RawLine]:
    return [
        line(page, FOOTER_Y, "SHINHAN LIFE", x=437, size=9.0),
        line(page, FOOTER_Y, str(page), x=522, size=10.0),
        line(page, FOOTER_Y + 1, f"2212152200000002{page:02d}", x=45, size=8.0),
    ]
