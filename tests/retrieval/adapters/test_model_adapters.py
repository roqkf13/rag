"""모델을 내려받는 어댑터 테스트(느림). `RAG_MODEL_TESTS=1`일 때만 돈다."""
import os

import pytest

from policy_rag.retrieval.domain.model import Query

pytestmark = pytest.mark.skipif(os.environ.get("RAG_MODEL_TESTS") != "1", reason="RAG_MODEL_TESTS=1일 때만")

CORPUS = [
    "보험료 납입이 연체되면 회사는 납입최고(독촉) 기간을 정하여 알려드립니다.",
    "계약자는 보험증권을 받은 날부터 15일 이내에 청약을 철회할 수 있습니다.",
    "치석제거(스케일링) 치료는 연간 1회를 한도로 보험금을 지급합니다.",
]


def test_dense_index_finds_paraphrase(tmp_path):
    from policy_rag.retrieval.adapters.dense_st import SentenceTransformerIndex
    index = SentenceTransformerIndex(CORPUS, "intfloat/multilingual-e5-small", cache_dir=tmp_path)
    assert index.search(Query("스케일링은 일 년에 몇 번 보장돼요?", None), 3)[0].passage_idx == 2
    again = SentenceTransformerIndex(CORPUS, "intfloat/multilingual-e5-small", cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.npy"))) == 1
    assert again.search(Query("청약 철회 기한", None), 1)[0].passage_idx == 1


def test_cross_encoder_scores_relevant_text_higher():
    from policy_rag.retrieval.adapters.cross_encoder import CrossEncoderReranker
    scores = CrossEncoderReranker("BAAI/bge-reranker-v2-m3").rerank(Query("청약 철회 기한은?", None), CORPUS)
    assert scores.index(max(scores)) == 1
