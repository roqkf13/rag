"""검색 컨텍스트가 바깥에 바라는 것(아웃바운드 포트). 색인은 만들 때 패시지 목록을 받고, 여기서는 찾기만 한다."""
from collections.abc import Sequence
from typing import Protocol

from policy_rag.policy.domain.model import Passage
from policy_rag.retrieval.domain.model import Candidate, Query


class LexicalIndex(Protocol):
    def search(self, query: Query, k: int) -> list[Candidate]: ...


class DenseIndex(Protocol):
    def search(self, query: Query, k: int) -> list[Candidate]: ...


class Reranker(Protocol):
    def rerank(self, query: Query, texts: Sequence[str]) -> list[float]: ...


class PassageWidener(Protocol):
    """고른 패시지를 제출용으로 넓힌다(약관 구조를 아는 쪽이 구현 — 조립 루트가 약관 컨텍스트의 포트를 꽂는다)."""

    def run(self, passages: Sequence[Passage]) -> list[Passage]: ...


class QueryRewriter(Protocol):
    """질문을 약관 용어로 바꾼 검색어를 만든다. 못 만들면 None(원래 질문만으로 검색한다)."""

    def rewrite(self, question: str) -> str | None: ...
