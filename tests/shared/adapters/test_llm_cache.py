import json
from types import SimpleNamespace

from policy_rag.shared.adapters.llm_cache import MODEL, CachedHaiku, mask_secrets

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}


class FakeMessages:
    def __init__(self, text='{"a": "x"}', stop_reason="end_turn"):
        self.text, self.stop_reason, self.calls = text, stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)],
                               stop_reason=self.stop_reason, usage=usage)


def _llm(tmp_path, messages):
    return CachedHaiku(cache_dir=tmp_path, client=SimpleNamespace(messages=messages))


def test_second_identical_call_uses_cache(tmp_path):
    messages = FakeMessages()
    llm = _llm(tmp_path, messages)
    assert llm.complete_json("sys", "user", SCHEMA, 1000) == {"a": "x"}
    assert _llm(tmp_path, messages).complete_json("sys", "user", SCHEMA, 1000) == {"a": "x"}
    assert len(messages.calls) == 1


def test_request_uses_haiku_schema_and_no_sampling_params(tmp_path):
    messages = FakeMessages()
    _llm(tmp_path, messages).complete_json("sys", "user", SCHEMA, 1000)
    call = messages.calls[0]
    assert call["model"] == MODEL == "claude-haiku-5-5"
    assert call["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert not {"temperature", "top_p", "top_k"} & set(call)


def test_refusal_or_bad_json_returns_none_and_counts(tmp_path):
    llm = _llm(tmp_path, FakeMessages(stop_reason="refusal"))
    assert llm.complete_json("sys", "u1", SCHEMA, 1000) is None
    llm2 = _llm(tmp_path, FakeMessages(text="not json"))
    assert llm2.complete_json("sys", "u2", SCHEMA, 1000) is None
    assert llm.stats["failures"] == 1 and llm2.stats["failures"] == 1


def test_usage_is_accumulated(tmp_path):
    llm = _llm(tmp_path, FakeMessages())
    llm.complete_json("sys", "u1", SCHEMA, 1000)
    llm.complete_json("sys", "u2", SCHEMA, 1000)
    assert llm.stats["input_tokens"] == 200 and llm.stats["output_tokens"] == 40 and llm.stats["api_calls"] == 2


def test_mask_secrets_hides_api_keys():
    assert "sk-ant-abc123" not in mask_secrets("error with key sk-ant-abc123 in it", extra=())
    assert "SECRETVALUE" not in mask_secrets("bad SECRETVALUE", extra=("SECRETVALUE",))


def test_sample_number_gets_fresh_answer_with_identical_request(tmp_path):
    messages = FakeMessages()
    base = CachedHaiku(cache_dir=tmp_path, client=SimpleNamespace(messages=messages))
    base.complete_json("sys", "user", SCHEMA, 1000)
    CachedHaiku(cache_dir=tmp_path, client=SimpleNamespace(messages=messages)).complete_json("sys", "user", SCHEMA, 1000)
    resample = CachedHaiku(cache_dir=tmp_path, client=SimpleNamespace(messages=messages), sample=1)
    resample.complete_json("sys", "user", SCHEMA, 1000)
    resample.complete_json("sys", "user", SCHEMA, 1000)
    assert len(messages.calls) == 2  # 기본(0) 1회 + 표본 1번 1회, 각자 캐시
    assert messages.calls[0] == messages.calls[1]  # API에 보내는 요청은 같다
