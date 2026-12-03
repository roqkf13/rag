"""검색 컨텍스트의 유스케이스(인바운드 포트 구현)."""
from collections.abc import Sequence

from policy_rag.policy.domain.model import Passage
from policy_rag.retrieval.application.ports.outbound import (
    DenseIndex,
    LexicalIndex,
    PassageWidener,
    QueryRewriter,
    Reranker,
)
from policy_rag.retrieval.domain.model import Candidate, Query, RetrievalConfig
from policy_rag.retrieval.domain.services import Deduplicator, RankFusion, RiderResolver


class RetrievePassages:
    """질문(+ 선택: 약관 용어로 바꾼 검색어) → 하이브리드 후보(RRF) → 특약 반영 → 재순위(원래 질문으로) → 중복 제거 → 상위 패시지
    → (선택) 제출용으로 넓히기."""

    def __init__(self, passages: Sequence[Passage], lexical: LexicalIndex | None, dense: DenseIndex | None,
                 reranker: Reranker | None, resolver: RiderResolver, config: RetrievalConfig,
                 widener: PassageWidener | None = None, rewriter: QueryRewriter | None = None) -> None:
        if lexical is None and dense is None:
            raise ValueError("lexical·dense 중 하나는 있어야 한다")
        self._passages = list(passages)
        self._indexes = [index for index in (lexical, dense) if index is not None]
        self._reranker = reranker
        self._widener = widener
        self._rewriter = rewriter
        self._resolver = resolver
        self._config = config
        self._deduplicator = (Deduplicator(config.dedup_threshold, config.dedup_mode)
                              if config.dedup_threshold else None)

    def run(self, question: str) -> list[Passage]:
        query = Query(question, self._resolver.resolve(question))
        rider = query.rider if self._config.rider_mode else None
        k = len(self._passages) if rider else self._config.cand
        queries = [query]
        if self._rewriter is not None:
            rewritten = self._rewriter.rewrite(question)
            if rewritten:
                queries.append(Query(rewritten, query.rider))
        fused = RankFusion.rrf([index.search(q, k) for q in queries for index in self._indexes], self._config.rrf_k)
        if rider:
            fused = self._apply_rider(fused, rider)
        pool = [self._passages[c.passage_idx] for c in fused[: self._config.cand]]
        widen_candidates = self._widener is not None and self._config.widen_stage == "candidates"
        if widen_candidates:
            pool = self._widener.run(pool)
        if self._reranker is not None:
            scores = self._reranker.rerank(query, [p.index_text for p in pool])
            pool = [p for _, p in sorted(zip(scores, pool), key=lambda pair: -pair[0])]
        if self._deduplicator is not None:
            pool = [pool[i] for i in self._deduplicator.keep([p.text for p in pool])]
        chosen = pool[: self._config.top_k]
        if self._widener is not None and not widen_candidates:
            return self._widener.run(chosen)
        return chosen

    def _apply_rider(self, fused: list[Candidate], rider: str) -> list[Candidate]:
        in_rider = [c for c in fused if self._passages[c.passage_idx].part_name == rider]
        if not in_rider:
            return fused
        if self._config.rider_mode == "filter":
            return in_rider
        return in_rider + [c for c in fused if self._passages[c.passage_idx].part_name != rider]
