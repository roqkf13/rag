from policy_rag.retrieval.adapters.bm25_kiwi import KiwiBm25Index, KiwiTokenizer
from policy_rag.retrieval.domain.model import Query

CORPUS = [
    "보험료 납입이 연체되면 회사는 납입최고(독촉) 기간을 정하여 알려드립니다.",
    "계약자는 보험증권을 받은 날부터 15일 이내에 청약을 철회할 수 있습니다.",
    "배꼽탈장 | K42",
]


def test_tokenizer_keeps_content_words_and_numbers():
    tokens = KiwiTokenizer().tokenize("은행에서 보험료를 냈는데 제3조 K42 10mm")
    assert {"은행", "보험료", "K", "42", "10", "mm"} <= set(tokens)
    assert "에서" not in tokens and "를" not in tokens


def test_search_ranks_matching_passage_first():
    index = KiwiBm25Index(CORPUS)
    assert index.search(Query("청약 철회는 며칠 안에 하나요?", None), 3)[0].passage_idx == 1
    assert index.search(Query("배꼽 탈장 분류코드", None), 3)[0].passage_idx == 2


def test_search_handles_unknown_words_and_large_k():
    index = KiwiBm25Index(CORPUS)
    result = index.search(Query("전혀없는단어조합", None), 10)
    assert len(result) <= len(CORPUS)


def test_model_adapters_pass_pinned_revision(monkeypatch, tmp_path):
    from policy_rag.retrieval.adapters import cross_encoder, dense_st
    seen = {}

    class FakeModel:
        def __init__(self, name, **kwargs):
            seen[name] = kwargs.get("revision")
            self.model = self

        def half(self):
            return self

        def encode(self, texts, **kwargs):
            import numpy as np
            return np.ones((len(texts), 2), dtype="float32")

    monkeypatch.setattr(dense_st, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(cross_encoder, "CrossEncoder", FakeModel)
    dense_st.SentenceTransformerIndex(["가"], "m/dense", cache_dir=tmp_path, revision="abc123")
    cross_encoder.CrossEncoderReranker("m/rerank", revision="def456")
    assert seen == {"m/dense": "abc123", "m/rerank": "def456"}
