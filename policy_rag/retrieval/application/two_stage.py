"""두 재순위기를 엮는다: 첫 단계로 전체를 줄 세운 뒤, 상위 top_m만 둘째 단계로 다시 줄 세운다.

Reranker 포트만 알고 그 포트를 그대로 구현하므로, 유스케이스(RetrievePassages)를 고치지 않고 끼울 수 있다.

keep_first_margin: 첫 단계 1·2위 점수 차가 이 값 이상이면(첫 단계가 확신하면) 첫 단계 1위를 맨 앞에 지킨다.
2026-12-02 분석 — Haiku가 1위로 올려 맞힌 문항은 교차 인코더 점수 차가 모두 0.17 이하, 확신하던 1위를 뒤집어 틀린 문항은 0.37 이상이었다.
second_view: 둘째 단계에 보여 줄 글로 바꾸는 함수(예: 같은 부의 앞뒤 원문으로 넓힌 글). 없거나 None을 돌려주면 원래 글.
group_of: 글 → 묶음(예: 같은 조항). 주면 둘째 단계 1위와 같은 묶음의 후보가 top_m 안에 더 있을 때 그중 첫 단계 최고점을 1위로,
둘째 단계 1위는 그다음으로 둔다(묶음을 모르면 None — 그대로). 2026-12-02 분석 — Haiku는 조항은 맞히고 조항 안의 위치를 틀리는 일이 많았다.
"""
from collections.abc import Callable, Sequence

from policy_rag.retrieval.application.ports.outbound import Reranker
from policy_rag.retrieval.domain.model import Query


class TwoStageReranker:
    def __init__(self, first: Reranker, second: Reranker, top_m: int, keep_first_margin: float | None = None,
                 second_view: Callable[[str], str | None] | None = None,
                 group_of: Callable[[str], object | None] | None = None) -> None:
        self._first = first
        self._second = second
        self._top_m = top_m
        self._keep_first_margin = keep_first_margin
        self._second_view = second_view
        self._group_of = group_of

    def rerank(self, query: Query, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        first_scores = self._first.rerank(query, texts)
        order = sorted(range(len(texts)), key=lambda i: -first_scores[i])
        top, rest = order[: self._top_m], order[self._top_m :]
        second_scores = self._second.rerank(query, [self._view(texts[i]) for i in top])
        first_top = top
        top = [top[j] for j in sorted(range(len(top)), key=lambda j: -second_scores[j])]
        top = self._best_first_in_group(texts, first_scores, first_top, top)
        if self._first_is_confident(first_scores, order) and top[0] != order[0]:
            top = [order[0]] + [i for i in top if i != order[0]]
        scores = [0.0] * len(texts)
        for rank, index in enumerate(top + rest):
            scores[index] = float(len(texts) - rank)
        return scores

    def _best_first_in_group(self, texts: Sequence[str], first_scores: list[float],
                             first_top: list[int], top: list[int]) -> list[int]:
        if self._group_of is None or not top:
            return top
        group = self._group_of(texts[top[0]])
        if group is None:
            return top
        same_group = [i for i in first_top if self._group_of(texts[i]) == group]
        best = max(same_group, key=lambda i: first_scores[i])
        return [best] + [i for i in top if i != best]

    def _view(self, text: str) -> str:
        return (self._second_view(text) or text) if self._second_view is not None else text

    def _first_is_confident(self, first_scores: list[float], order: list[int]) -> bool:
        if self._keep_first_margin is None or len(order) < 2:
            return False
        return first_scores[order[0]] - first_scores[order[1]] >= self._keep_first_margin
