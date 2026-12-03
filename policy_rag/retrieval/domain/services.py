"""검색 컨텍스트의 도메인 서비스: 순위 융합·특약 판별·중복 제거(모두 순수 함수)."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

from policy_rag.retrieval.domain.model import Candidate
from policy_rag.shared.domain.text import bigram_coverage, normalize

TRAILING_PARENTHESES = re.compile(r"\(.*\)$")
TRAILING_EDITION = re.compile(r"[A-Z0-9]+$")  # 「A10」「II」 같은 판 표시(정규화 뒤)


class RankFusion:
    @staticmethod
    def rrf(lists: Sequence[Sequence[Candidate]], k: int) -> list[Candidate]:
        """Reciprocal Rank Fusion: 점수 = Σ 1/(k + 순위). 동점이면 패시지 순서."""
        scores: dict[int, float] = defaultdict(float)
        for candidates in lists:
            for rank, candidate in enumerate(candidates, 1):
                scores[candidate.passage_idx] += 1.0 / (k + rank)
        return [Candidate(idx, score) for idx, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


class RiderResolver:
    """질문이 이름으로 가리키는 특약을 찾는다. main_part_name을 주면 특약이 없을 때 「주계약」 언급도 받는다.

    「주계약」은 특약 질문에도 자주 나와서(「주계약 보험료가 면제돼도 특약 보험료는…」) 기본으로 끈다.

    정규화(NFKC·공백·기호 제거) 뒤 비교하고, 「(무배당, 갱신형)」과 판 표시(A10·Ⅱ)가 빠진 이름도 받아 준다.
    여러 이름이 맞으면 가장 긴 이름을 고른다.
    """

    def __init__(self, rider_names: Sequence[str], main_part_name: str | None = None) -> None:
        self._main_part_name = main_part_name
        self._keys: list[tuple[str, str]] = []
        for name in rider_names:
            full = normalize(TRAILING_PARENTHESES.sub("", name))
            for key in {full, TRAILING_EDITION.sub("", full)}:
                if key:
                    self._keys.append((key, name))

    def resolve(self, question: str) -> str | None:
        normalized = normalize(question)
        matches = [(len(key), name) for key, name in self._keys if key in normalized]
        if matches:
            return max(matches)[1]
        if self._main_part_name and normalize(self._main_part_name) in normalized:
            return self._main_part_name
        return None


class Deduplicator:
    """앞 순위부터 남기되, 이미 남긴 것과 threshold 이상 겹치면 뺀다.

    symmetric: 겹침 = 양방향 bigram 포함률의 최댓값(짧은 앞 패시지가 그것을 품은 긴 뒤 패시지도 뺀다).
    contained: 뒤 패시지가 앞 패시지에 담긴 비율만 본다(긴 뒤 패시지는 새 내용이 있으니 남긴다).
    """

    def __init__(self, threshold: float, mode: str = "symmetric") -> None:
        self._threshold = threshold
        self._mode = mode

    def keep(self, texts: Sequence[str]) -> list[int]:
        kept: list[int] = []
        for i, text in enumerate(texts):
            if all(self._overlap(texts[j], text) < self._threshold for j in kept):
                kept.append(i)
        return kept

    def _overlap(self, earlier: str, later: str) -> float:
        contained = bigram_coverage(earlier, later)
        return contained if self._mode == "contained" else max(contained, bigram_coverage(later, earlier))
