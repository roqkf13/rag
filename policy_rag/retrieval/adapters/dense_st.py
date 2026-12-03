"""드리븐 어댑터: sentence-transformers 임베딩 색인(코사인). 패시지 임베딩은 파일로 캐시한다."""
import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from policy_rag.retrieval.domain.model import Candidate, Query

# 모델별 (질문 접두어, 패시지 접두어)
PREFIXES = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
}
MAX_SEQ_LENGTH = 512
BATCH_SIZE = 16


class SentenceTransformerIndex:
    def __init__(self, texts: Sequence[str], model_name: str, cache_dir: Path, revision: str | None = None) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(model_name, device=device, revision=revision)
        self._revision = revision
        self._model.max_seq_length = MAX_SEQ_LENGTH
        if device == "cuda":
            self._model.half()
        self._query_prefix, passage_prefix = PREFIXES.get(model_name, ("", ""))
        self._embeddings = self._load_or_encode([passage_prefix + t for t in texts], model_name, Path(cache_dir))

    def search(self, query: Query, k: int) -> list[Candidate]:
        vector = self._encode([self._query_prefix + query.text])[0]
        scores = self._embeddings @ vector
        top = np.argsort(-scores, kind="stable")[: min(k, len(scores))]
        return [Candidate(int(i), float(scores[i])) for i in top]

    def _load_or_encode(self, texts: list[str], model_name: str, cache_dir: Path) -> np.ndarray:
        identity = model_name + "@" + (self._revision or "") + "\x00"
        digest = hashlib.sha256((identity + "\x00".join(texts)).encode("utf-8")).hexdigest()[:16]
        path = cache_dir / f"{model_name.replace('/', '__')}-{digest}.npy"
        if path.exists():
            return np.load(path)
        embeddings = self._encode(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        return embeddings

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
