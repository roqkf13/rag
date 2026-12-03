"""약관 컨텍스트가 바깥에 바라는 것(아웃바운드 포트)."""
from typing import Protocol

from policy_rag.policy.domain.model import OutlineEntry, PolicyDocument, RawLine


class PdfReader(Protocol):
    def read_lines(self, path: str) -> list[RawLine]: ...

    def read_outline(self, path: str) -> list[OutlineEntry]: ...


class PolicyRepository(Protocol):
    def save(self, document: PolicyDocument) -> None: ...

    def load(self) -> PolicyDocument: ...
