import json

from policy_rag.evaluation.adapters.haiku_question_writer import HaikuQuestionWriter
from policy_rag.evaluation.domain.model import SourceBlock
from tests.evaluation.domain.test_dev_set_sampler import DOC


class FakeLlm:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete_json(self, system, user, schema, max_tokens):
        self.calls.append({"system": system, "user": user, "schema": schema})
        return self.reply


def _source(name):
    part = DOC.part(name)
    return SourceBlock(part, part.articles[0], part.articles[0].blocks[0])


def test_writer_returns_question_and_evidence():
    llm = FakeLlm({"evidence": "근거 문장", "question": "질문입니까?"})
    assert HaikuQuestionWriter(llm).write(_source("주계약"), "일상 표현", False) == ("질문입니까?", "근거 문장")


def test_system_prompt_is_static_and_user_has_excerpt_then_request():
    llm = FakeLlm({"evidence": "e", "question": "q"})
    writer = HaikuQuestionWriter(llm)
    writer.write(_source("주계약"), "일상 표현", False)
    writer.write(_source("표준하체인수특약"), "특약 지정", True)
    first, second = llm.calls
    assert first["system"] == second["system"]
    assert "주계약 0번" not in first["system"]
    assert first["user"].index("주계약 0번") < first["user"].index("# 요청")
    assert "표준하체인수특약" in second["user"].split("# 요청")[1]
    assert list(first["schema"]["properties"]) == ["evidence", "question"]


def test_writer_returns_none_for_empty_or_failed_reply():
    assert HaikuQuestionWriter(FakeLlm(None)).write(_source("주계약"), "일상 표현", False) is None
    assert HaikuQuestionWriter(FakeLlm({"evidence": "", "question": ""})).write(
        _source("주계약"), "일상 표현", False) is None


def test_long_mode_asks_for_multi_sentence_evidence_and_two_part_question():
    llm = FakeLlm({"evidence": "e", "question": "q"})
    HaikuQuestionWriter(llm, evidence="long").write(_source("주계약"), "복합 질문", False)
    HaikuQuestionWriter(llm).write(_source("주계약"), "일상 표현", False)
    long_system, short_system = llm.calls[0]["system"], llm.calls[1]["system"]
    assert long_system != short_system
    assert "120" in long_system and "400" in long_system and "두 가지" in long_system
    assert "30~200자" in short_system


def test_unknown_evidence_mode_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        HaikuQuestionWriter(FakeLlm(None), evidence="medium")


def test_plain_mode_uses_layperson_prompt_and_states_one_or_two_things():
    llm = FakeLlm({"evidence": "e", "question": "q"})
    writer = HaikuQuestionWriter(llm, evidence="plain")
    writer.write(_source("주계약"), "일상 표현", False)
    writer.write(_source("주계약"), "일상 표현", False, two_part=True)
    one, two = llm.calls
    assert "상담 창구" in one["system"] and "네 글자 이상" in one["system"]
    assert "질문 형태: 한 가지만 묻는다" in one["user"] and "질문 형태: 근거 안의 두 가지" in two["user"]
    assert one["user"].index("질문 형태") > one["user"].index("질문 유형")


def test_short_mode_message_is_unchanged_by_two_part_flag():
    llm = FakeLlm({"evidence": "e", "question": "q"})
    HaikuQuestionWriter(llm).write(_source("주계약"), "일상 표현", False)
    HaikuQuestionWriter(llm).write(_source("주계약"), "일상 표현", False, two_part=True)
    assert llm.calls[0]["user"] == llm.calls[1]["user"] and "질문 형태" not in llm.calls[0]["user"]
