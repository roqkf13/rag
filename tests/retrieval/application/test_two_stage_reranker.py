from policy_rag.retrieval.application.two_stage import TwoStageReranker
from policy_rag.retrieval.domain.model import Query

Q = Query("질문", None)


class ByNumber:
    """텍스트 끝 숫자가 점수."""

    def __init__(self):
        self.seen = []

    def rerank(self, query, texts):
        self.seen.append(list(texts))
        return [float(t.split()[-1]) for t in texts]


class Reverse:
    """받은 순서를 뒤집는 점수."""

    def __init__(self):
        self.seen = []

    def rerank(self, query, texts):
        self.seen.append(list(texts))
        return [float(i) for i in range(len(texts))]


def _order(scores, texts):
    return [t for _, t in sorted(zip(scores, texts), key=lambda pair: -pair[0])]


def test_second_stage_reorders_only_top_m_of_first_stage():
    texts = ["a 1", "b 5", "c 3", "d 4", "e 2"]
    first, second = ByNumber(), Reverse()
    scores = TwoStageReranker(first, second, top_m=3).rerank(Q, texts)
    assert second.seen == [["b 5", "d 4", "c 3"]]
    assert _order(scores, texts) == ["c 3", "d 4", "b 5", "e 2", "a 1"]


def test_top_m_larger_than_texts_and_empty_input():
    first, second = ByNumber(), Reverse()
    assert _order(TwoStageReranker(first, second, top_m=10).rerank(Q, ["x 1", "y 2"]), ["x 1", "y 2"]) == ["x 1", "y 2"]
    assert TwoStageReranker(ByNumber(), Reverse(), top_m=3).rerank(Q, []) == []


class Fixed:
    """정해 둔 점수를 돌려준다."""

    def __init__(self, scores):
        self.scores = scores

    def rerank(self, query, texts):
        return self.scores[: len(texts)]


def _final(scores, texts):
    return [t for _, t in sorted(zip(scores, texts), key=lambda pair: -pair[0])]


def test_confident_first_stage_top_is_kept_first():
    texts = ["a", "b", "c", "d"]
    first = Fixed([0.9, 0.4, 0.3, 0.2])          # 1·2위 차 0.5
    second = Fixed([0.0, 3.0, 2.0, 1.0])          # 둘째 단계는 b를 1위로
    keep = TwoStageReranker(first, second, top_m=4, keep_first_margin=0.3).rerank(Q, texts)
    plain = TwoStageReranker(first, second, top_m=4).rerank(Q, texts)
    assert _final(plain, texts)[0] == "b"
    assert _final(keep, texts) == ["a", "b", "c", "d"]


def test_unconfident_first_stage_follows_second_stage():
    texts = ["a", "b", "c"]
    first = Fixed([0.50, 0.45, 0.1])              # 1·2위 차 0.05
    second = Fixed([0.0, 2.0, 1.0])
    scores = TwoStageReranker(first, second, top_m=3, keep_first_margin=0.3).rerank(Q, texts)
    assert _final(scores, texts) == ["b", "c", "a"]


class Recording:
    def __init__(self, scores_by_text):
        self.scores_by_text, self.seen = scores_by_text, []

    def rerank(self, query, texts):
        self.seen.append(list(texts))
        return [self.scores_by_text.get(t, 0.0) for t in texts]


def test_second_view_changes_only_what_second_stage_sees():
    texts = ["a", "b", "c"]
    first = Recording({"a": 3.0, "b": 2.0, "c": 1.0})
    second = Recording({"B 넓힘": 5.0, "A 넓힘": 1.0, "C 넓힘": 0.0})
    view = {"a": "A 넓힘", "b": "B 넓힘", "c": "C 넓힘"}
    scores = TwoStageReranker(first, second, top_m=3, second_view=view.get).rerank(Q, texts)
    assert first.seen == [["a", "b", "c"]]
    assert second.seen == [["A 넓힘", "B 넓힘", "C 넓힘"]]
    assert _final(scores, texts) == ["b", "a", "c"]


GROUPS = {"a": "X", "b": "Y", "c": "X", "d": "Y"}


def test_same_group_candidate_with_best_first_score_goes_first():
    texts = ["a", "b", "c", "d"]
    first = Fixed([0.9, 0.8, 0.7, 0.6])
    second = Fixed([1.0, 2.0, 3.0, 0.0])          # 둘째 단계 순서: c, b, a, d — c와 같은 묶음 X에는 a(첫 단계 최고)
    scores = TwoStageReranker(first, second, top_m=4, group_of=GROUPS.get).rerank(Q, texts)
    assert _final(scores, texts) == ["a", "c", "b", "d"]


def test_second_stage_pick_stays_first_when_it_is_best_in_its_group():
    texts = ["a", "b", "c", "d"]
    first = Fixed([0.9, 0.8, 0.7, 0.6])
    second = Fixed([3.0, 2.0, 1.0, 0.0])          # a가 1위이고 묶음 X에서 첫 단계 최고
    scores = TwoStageReranker(first, second, top_m=4, group_of=GROUPS.get).rerank(Q, texts)
    assert _final(scores, texts) == ["a", "b", "c", "d"]


def test_group_rule_looks_only_inside_top_m_and_ignores_unknown_groups():
    texts = ["a", "b", "c", "d"]
    first = Fixed([0.9, 0.8, 0.7, 0.6])
    second = Fixed([0.0, 1.0])                    # top_m=2: a, b만 둘째 단계 → b, a
    scores = TwoStageReranker(first, second, top_m=2, group_of={"b": "Y", "d": "Y"}.get).rerank(Q, texts)
    assert _final(scores, texts)[:2] == ["b", "a"]   # 같은 묶음 d는 top_m 밖이라 보지 않는다
    unknown = TwoStageReranker(first, Fixed([1.0, 2.0, 3.0, 0.0]), top_m=4, group_of={}.get).rerank(Q, texts)
    assert _final(unknown, texts)[0] == "c"          # 묶음을 모르면(None) 그대로
