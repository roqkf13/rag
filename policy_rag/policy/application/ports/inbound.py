"""약관 컨텍스트가 바깥에 약속하는 유스케이스(인바운드 포트)."""
from collections.abc import Sequence
from typing import Protocol

from policy_rag.policy.domain.model import Passage, PolicyDocument, SegmentationPolicy


class InterpretPolicyPort(Protocol):
    def run(self, path: str) -> PolicyDocument: ...


class SegmentPassagesPort(Protocol):
    def run(self, policy: SegmentationPolicy) -> list[Passage]: ...


class ExpandPassagesPort(Protocol):
    def run(self, passages: Sequence[Passage]) -> list[Passage]: ...
