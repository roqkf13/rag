from policy_rag.retrieval.adapters.haiku_query_rewriter import HaikuQueryRewriter
from tests.retrieval.adapters.test_haiku_reranker import FakeLlm


def test_rewrite_joins_query_and_keywords():
    llm = FakeLlm({"keywords": ["해지", "해약환급금"], "query": "계약 해지 시 해약환급금 지급 기한"})
    assert HaikuQueryRewriter(llm).rewrite("그만두면 돈은 언제 받아요?") == "계약 해지 시 해약환급금 지급 기한 해지 해약환급금"


def test_rewrite_returns_none_on_failure_or_empty():
    assert HaikuQueryRewriter(FakeLlm(None)).rewrite("질문") is None
    assert HaikuQueryRewriter(FakeLlm({"keywords": [], "query": " "})).rewrite("질문") is None


def test_prompt_is_static_and_question_goes_last():
    llm = FakeLlm({"keywords": ["가"], "query": "나"})
    HaikuQueryRewriter(llm).rewrite("보험료 영수증 질문")
    call = llm.calls[0]
    assert "보험료 영수증 질문" not in call["system"] and call["user"].rstrip().endswith("보험료 영수증 질문")
    assert list(call["schema"]["properties"]) == ["keywords", "query"]
