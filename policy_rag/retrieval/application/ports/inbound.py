"""검색 컨텍스트가 바깥에 약속하는 유스케이스(인바운드 포트)."""
from typing import Protocol

from policy_rag.policy.domain.model import Passage


class RetrievePassagesPort(Protocol):
    def run(self, question: str) -> list[Passage]: ...
