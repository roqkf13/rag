"""드리븐 어댑터: sentence-transformers CrossEncoder 재순위기."""
from collections.abc import Sequence

import torch
from sentence_transformers import CrossEncoder

from policy_rag.retrieval.domain.model import Query

MAX_LENGTH = 512
BATCH_SIZE = 16


class CrossEncoderReranker:
    def __init__(self, model_name: str, revision: str | None = None) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = CrossEncoder(model_name, device=device, max_length=MAX_LENGTH, revision=revision)
        if device == "cuda":
            self._model.model.half()

    def rerank(self, query: Query, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict([(query.text, text) for text in texts], batch_size=BATCH_SIZE,
                                     show_progress_bar=False)
        return [float(s) for s in scores]
