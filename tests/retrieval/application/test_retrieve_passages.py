from policy_rag.policy.domain.model import Passage
from policy_rag.retrieval.application.use_cases import RetrievePassages
from policy_rag.retrieval.domain.model import Candidate, RetrievalConfig
from policy_rag.retrieval.domain.services import RiderResolver

RIDER = "표준하체인수특약"
PASSAGES = [Passage(f"p{i}", f"패시지 {i}번 " + "".join(chr(0xAC00 + i * 40 + j) for j in range(30)),
                    RIDER if i % 2 else "주계약", "", 1)
            for i in range(12)]


class FakeIndex:
    def __init__(self, order):
        self.order, self.calls = order, []

    def search(self, query, k):
        self.calls.append((query, k))
        return [Candidate(i, 1.0 / (r + 1)) for r, i in enumerate(self.order[:k])]


class FakeReranker:
    """패시지 번호가 클수록 높은 점수."""

    def rerank(self, query, texts):
        return [float(t.split("번")[0].split()[-1]) for t in texts]


def _run(question, lexical=None, dense=None, reranker=None, **cfg):
    config = RetrievalConfig(cand=6, **cfg)
    return RetrievePassages(PASSAGES, lexical, dense, reranker, RiderResolver([RIDER]), config).run(question)


def test_returns_between_one_and_five_passages():
    result = _run("질문", lexical=FakeIndex(list(range(12))))
    assert 1 <= len(result) <= 5


def test_lexical_only_dense_only_and_both_work():
    order = [3, 1, 4, 0, 5, 9, 2, 6]
    assert [p.id for p in _run("질문", lexical=FakeIndex(order))][:2] == ["p3", "p1"]
    assert [p.id for p in _run("질문", dense=FakeIndex(order))][:2] == ["p3", "p1"]
    both = _run("질문", lexical=FakeIndex(order), dense=FakeIndex(list(reversed(order))))
    assert len(both) == 5


def test_reranker_reorders_candidates():
    result = _run("질문", lexical=FakeIndex([0, 1, 2, 3, 4, 5, 6]), reranker=FakeReranker())
    assert [p.id for p in result] == ["p5", "p4", "p3", "p2", "p1"]


def test_rider_filter_keeps_only_rider_passages():
    index = FakeIndex(list(range(12)))
    result = _run(f"{RIDER}에서 질문", lexical=index, rider_mode="filter")
    assert all(p.part_name == RIDER for p in result)
    assert index.calls[0][1] == len(PASSAGES)


def test_rider_prefer_puts_rider_passages_first():
    result = _run(f"{RIDER}에서 질문", lexical=FakeIndex([0, 2, 1, 4, 3]), rider_mode="prefer")
    assert [p.part_name for p in result][:2] == [RIDER, RIDER]
    assert "주계약" in [p.part_name for p in result]


def test_no_rider_in_question_means_no_filter():
    result = _run("특약 이름 없는 질문", lexical=FakeIndex([0, 2, 4, 1]), rider_mode="filter")
    assert [p.id for p in result][:3] == ["p0", "p2", "p4"]


def test_dedup_can_be_turned_off():
    twin = [Passage("a", "같은 내용의 패시지입니다 " * 5, "주계약", "", 1), Passage("b", "같은 내용의 패시지입니다 " * 5, "주계약", "", 1)]
    config = RetrievalConfig(cand=5, dedup_threshold=None)
    result = RetrievePassages(twin, FakeIndex([0, 1]), None, None, RiderResolver([]), config).run("질문")
    assert [p.id for p in result] == ["a", "b"]
    on = RetrievePassages(twin, FakeIndex([0, 1]), None, None, RiderResolver([]), RetrievalConfig(cand=5)).run("질문")
    assert [p.id for p in on] == ["a"]


class RecordingWidener:
    def __init__(self):
        self.calls = []

    def run(self, passages):
        self.calls.append([p.id for p in passages])
        return [Passage(p.id, p.text + " 넓힘", p.part_name, p.article_title, p.page) for p in passages]


def test_widener_runs_after_dedup_on_final_passages_only():
    widener = RecordingWidener()
    result = RetrievePassages(PASSAGES, FakeIndex([0, 1, 2, 3, 4, 5, 6]), None, None, RiderResolver([RIDER]),
                              RetrievalConfig(cand=6), widener=widener).run("질문")
    assert widener.calls == [["p0", "p1", "p2", "p3", "p4"]]
    assert all(p.text.endswith(" 넓힘") for p in result)


def test_widen_candidates_stage_widens_before_rerank_and_dedup():
    widener = RecordingWidener()
    reranker_seen = []

    class SeeingReranker(FakeReranker):
        def rerank(self, query, texts):
            reranker_seen.extend(texts)
            return super().rerank(query, texts)

    config = RetrievalConfig(cand=6, widen_stage="candidates")
    result = RetrievePassages(PASSAGES, FakeIndex([0, 1, 2, 3, 4, 5]), None, SeeingReranker(), RiderResolver([RIDER]),
                              config, widener=widener).run("질문")
    assert widener.calls == [["p0", "p1", "p2", "p3", "p4", "p5"]]
    assert all(t.endswith(" 넓힘") for t in reranker_seen)
    assert [p.id for p in result] == ["p5", "p4", "p3", "p2", "p1"]
    assert all(p.text.endswith(" 넓힘") and not p.text.endswith(" 넓힘 넓힘") for p in result)


def test_config_validates_widen_stage():
    import pytest
    assert RetrievalConfig().widen_stage == "final"
    with pytest.raises(ValueError):
        RetrievalConfig(widen_stage="sometimes")


class FakeRewriter:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def rewrite(self, question):
        self.calls.append(question)
        return self.reply


class QueryRecordingIndex(FakeIndex):
    def search(self, query, k):
        self.calls.append((query.text, k))
        order = [7, 6, 5] if "약관 용어" in query.text else [0, 1, 2]
        return [Candidate(i, 1.0) for i in order[:k]]


def test_rewritten_query_is_searched_too_and_fused():
    index = QueryRecordingIndex([])
    rewriter = FakeRewriter("약관 용어 검색어")
    result = RetrievePassages(PASSAGES, index, None, None, RiderResolver([RIDER]), RetrievalConfig(cand=6),
                              rewriter=rewriter).run("일상 질문")
    assert [q for q, _ in index.calls] == ["일상 질문", "약관 용어 검색어"]
    assert rewriter.calls == ["일상 질문"]
    assert {"p7", "p0"} <= {p.id for p in result}


def test_failed_rewrite_falls_back_to_original_query_only():
    index = QueryRecordingIndex([])
    RetrievePassages(PASSAGES, index, None, None, RiderResolver([RIDER]), RetrievalConfig(cand=6),
                     rewriter=FakeRewriter(None)).run("일상 질문")
    assert [q for q, _ in index.calls] == ["일상 질문"]


def test_reranker_judges_with_original_question():
    seen = []

    class SeeingReranker(FakeReranker):
        def rerank(self, query, texts):
            seen.append(query.text)
            return super().rerank(query, texts)

    RetrievePassages(PASSAGES, QueryRecordingIndex([]), None, SeeingReranker(), RiderResolver([RIDER]),
                     RetrievalConfig(cand=6), rewriter=FakeRewriter("약관 용어 검색어")).run("일상 질문")
    assert seen == ["일상 질문"]
