"""드리븐 어댑터: Kiwi 형태소(내용어) + bm25s 로 만든 어휘 색인."""
from collections.abc import Sequence

import bm25s
from kiwipiepy import Kiwi

from policy_rag.retrieval.domain.model import Candidate, Query

CONTENT_TAGS = ("NNG", "NNP", "NNB", "NR", "NP", "VV", "VA", "XR", "SL", "SN", "SH", "MAG", "MM")


class KiwiTokenizer:
    def __init__(self) -> None:
        self._kiwi = Kiwi()

    def tokenize(self, text: str) -> list[str]:
        return [token.form for token in self._kiwi.tokenize(text) if token.tag.startswith(CONTENT_TAGS)]

    def tokenize_many(self, texts: Sequence[str]) -> list[list[str]]:
        return [self.tokenize(text) for text in texts]


class KiwiBm25Index:
    def __init__(self, texts: Sequence[str], tokenizer: KiwiTokenizer | None = None) -> None:
        self._tokenizer = tokenizer or KiwiTokenizer()
        self._size = len(texts)
        self._bm25 = bm25s.BM25()
        self._bm25.index(self._tokenizer.tokenize_many(texts), show_progress=False)

    def search(self, query: Query, k: int) -> list[Candidate]:
        tokens = self._tokenizer.tokenize(query.text) or [query.text]
        indices, scores = self._bm25.retrieve([tokens], k=min(k, self._size), show_progress=False)
        return [Candidate(int(i), float(s)) for i, s in zip(indices[0], scores[0])]
