from policy_rag.retrieval.adapters.haiku_reranker import HaikuReranker
from policy_rag.retrieval.domain.model import Query


class FakeLlm:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete_json(self, system, user, schema, max_tokens):
        self.calls.append({"system": system, "user": user, "schema": schema})
        return self.reply


TEXTS = ["주계약 제1조\n첫째", "특약 제2조\n둘째", "별첨\n셋째"]


def _order(scores):
    return [t for _, t in sorted(zip(scores, TEXTS), key=lambda pair: -pair[0])]


def test_ranking_is_converted_to_scores_and_missing_keep_order():
    llm = FakeLlm({"reason": "둘째가 근거", "ranking": [2]})
    assert _order(HaikuReranker(llm).rerank(Query("질문?", None), TEXTS)) == [TEXTS[1], TEXTS[0], TEXTS[2]]


def test_invalid_and_duplicate_numbers_are_ignored():
    llm = FakeLlm({"reason": "", "ranking": [9, 3, 3, 0, 1]})
    assert _order(HaikuReranker(llm).rerank(Query("질문?", None), TEXTS)) == [TEXTS[2], TEXTS[0], TEXTS[1]]


def test_failed_reply_keeps_original_order():
    assert _order(HaikuReranker(FakeLlm(None)).rerank(Query("질문?", None), TEXTS)) == TEXTS


def test_prompt_static_system_passages_before_question_and_reason_first():
    llm = FakeLlm({"reason": "", "ranking": []})
    HaikuReranker(llm).rerank(Query("보험료 영수증은?", None), TEXTS)
    call = llm.calls[0]
    assert "첫째" not in call["system"] and "보험료 영수증" not in call["system"]
    assert call["user"].index("[1]") < call["user"].index("보험료 영수증은?")
    assert list(call["schema"]["properties"]) == ["reason", "ranking"]


class ContentAndPositionLlm:
    """「정답」이 든 패시지를 맨 앞에, 나머지는 보여 준 순서대로(위치 편향) 돌려준다."""

    def __init__(self):
        self.calls = []

    def complete_json(self, system, user, schema, max_tokens):
        self.calls.append(user)
        blocks = user.split("# 질문")[0].split("\n\n[")
        numbers = list(range(1, len(blocks) + 1))
        answer = [n for n, b in zip(numbers, blocks) if "정답" in b]
        return {"reason": "", "ranking": answer + [n for n in numbers if n not in answer]}


def test_two_passes_show_reversed_order_and_combine_by_rank_sum():
    texts = ["가 패시지", "나 패시지", "다 정답 패시지", "라 패시지"]
    llm = ContentAndPositionLlm()
    scores = HaikuReranker(llm, passes=2).rerank(Query("질문?", None), texts)
    order = [t for _, t in sorted(zip(scores, texts), key=lambda pair: -pair[0])]
    assert len(llm.calls) == 2
    assert llm.calls[1].index("라 패시지") < llm.calls[1].index("가 패시지")
    assert order[0] == "다 정답 패시지"
    assert order[1:] == ["가 패시지", "나 패시지", "라 패시지"]  # 위치 편향은 상쇄되고 동점은 원래 순서


def test_prompt_versions_v1_is_default_and_v2_adds_body_first_rule():
    from policy_rag.retrieval.adapters.haiku_reranker import PROMPTS, SYSTEM
    llm = FakeLlm({"reason": "", "ranking": []})
    HaikuReranker(llm).rerank(Query("질문?", None), TEXTS)
    HaikuReranker(llm, prompt="v2").rerank(Query("질문?", None), TEXTS)
    v1, v2 = llm.calls[0]["system"], llm.calls[1]["system"]
    assert v1 == SYSTEM == PROMPTS["v1"]
    assert v2 != v1 and v2.startswith(v1.split("# 출력")[0].rstrip()[:200])
    assert "요약서" in v2 and "요약서" not in v1


def test_unknown_prompt_version_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        HaikuReranker(FakeLlm(None), prompt="v9")


class CapRecordingLlm(FakeLlm):
    def complete_json(self, system, user, schema, max_tokens):
        self.caps = getattr(self, "caps", []) + [max_tokens]
        return super().complete_json(system, user, schema, max_tokens)


def test_response_cap_defaults_to_1500_and_can_be_raised_for_deeper_thinking():
    default, raised = CapRecordingLlm({"reason": "r", "ranking": [1]}), CapRecordingLlm({"reason": "r", "ranking": [1]})
    HaikuReranker(default).rerank(Query("q", None), TEXTS)
    HaikuReranker(raised, max_tokens=16000).rerank(Query("q", None), TEXTS)
    assert default.caps == [1500] and raised.caps == [16000]
