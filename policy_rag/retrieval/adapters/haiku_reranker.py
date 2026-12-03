"""드리븐 어댑터(ACL): Haiku에게 후보 패시지를 근거 관련도 순으로 줄 세우게 한다(목록형 재순위).

기법: 섹션 구조 system(고정, 캐시) + user는 패시지 먼저·질문과 요청 마지막 + 구조화 출력(이유 → 순위).
응답의 번호는 코드가 검증한다(범위 밖·중복은 버리고, 빠진 패시지는 원래 순서대로 뒤에 붙인다).
"""
from collections.abc import Sequence
from typing import Protocol

from policy_rag.retrieval.domain.model import Query

MAX_TOKENS = 1500  # thinking 포함 상한(effort low 기준). 생각 강도를 올리면 생각 토큰도 이 안에 들어가므로 더 크게 준다
ALLOWED_PASSES = (1, 2)

SYSTEM = """# 역할
너는 보험 약관 검색 결과를 검토하는 심사자다.

# 작업
질문 하나와 번호가 붙은 약관 패시지 여러 개를 받는다. 질문에 답하는 근거 문장을 그대로 담고 있는 패시지일수록 앞에 오도록 번호를 줄 세운다.

# 규칙
1. 질문과 같은 낱말이 많은 패시지가 아니라, 질문의 답(숫자·기간·조건·정의·코드)이 실제로 적힌 패시지를 앞에 둔다.
2. 질문이 특약 이름을 대면, 패시지 첫 줄의 부 이름이 그 특약인 것을 앞에 둔다. 특약 이름이 없으면 부를 가리지 않는다.
3. 질문이 일상 표현으로 물으면 약관 용어로 바꿔 생각한다(예: 이빨 → 치아, 돈을 받는다 → 보험금 지급).
4. 근거가 없는 패시지는 목록에서 빼도 된다.

# 출력
reason에 판단 근거를 한 문장으로 적고, ranking에 패시지 번호를 관련 높은 순서로 적는다."""

# v2 = v1 + 규칙 5(본문 우선). v1은 바꾸지 않는다 — 후보 B의 캐시·재현이 v1에 묶여 있다.
BODY_FIRST_RULE = ("5. 질문이 약관 요약서·가이드북·핵심 체크항목·용어 해설 같은 안내 자료를 가리키지 않으면, "
                   "약관 본문(주계약·특약의 조항, 부표·별표·별첨)에 적힌 패시지를 같은 내용을 풀어 쓴 안내 패시지보다 앞에 둔다.")
SYSTEM_V2 = SYSTEM.replace("4. 근거가 없는 패시지는 목록에서 빼도 된다.\n",
                           "4. 근거가 없는 패시지는 목록에서 빼도 된다.\n" + BODY_FIRST_RULE + "\n")
assert SYSTEM_V2 != SYSTEM
PROMPTS = {"v1": SYSTEM, "v2": SYSTEM_V2}

SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["reason", "ranking"],
    "additionalProperties": False,
}


class JsonCompleter(Protocol):
    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int) -> dict | None: ...


class HaikuReranker:
    """passes=2면 같은 후보를 뒤집은 순서로 한 번 더 묻고 두 순위를 순위 합으로 합친다(위치 편향 상쇄).

    실패한 질의(None)는 합산에서 빼고, 모두 실패하면 원래 순서를 지킨다. 동점은 원래 순서.
    """

    def __init__(self, llm: JsonCompleter, passes: int = 1, prompt: str = "v1", max_tokens: int = MAX_TOKENS) -> None:
        if passes not in ALLOWED_PASSES:
            raise ValueError(f"passes={passes}는 {ALLOWED_PASSES} 중 하나")
        if prompt not in PROMPTS:
            raise ValueError(f"prompt={prompt!r}는 {tuple(PROMPTS)} 중 하나")
        self._llm = llm
        self._passes = passes
        self._system = PROMPTS[prompt]
        self._max_tokens = max_tokens

    def rerank(self, query: Query, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        size = len(texts)
        presentations = [list(range(size)), list(reversed(range(size)))][: self._passes]
        rank_sum = [0] * size
        for presented in presentations:
            order = self._ask(query, texts, presented)
            if order is None:
                continue
            for position, index in enumerate(order):
                rank_sum[index] += position
        final = sorted(range(size), key=lambda i: (rank_sum[i], i))
        scores = [0.0] * size
        for rank, index in enumerate(final):
            scores[index] = float(size - rank)
        return scores

    def _ask(self, query: Query, texts: Sequence[str], presented: list[int]) -> list[int] | None:
        reply = self._llm.complete_json(self._system, _user_message(query, [texts[i] for i in presented]), SCHEMA,
                                        self._max_tokens)
        if not reply:
            return None
        listed = _valid_ranking(reply.get("ranking", []), len(presented))
        return [presented[j] for j in listed] + [presented[j] for j in range(len(presented)) if j not in listed]


def _valid_ranking(ranking: list, size: int) -> list[int]:
    valid: list[int] = []
    for number in ranking:
        if isinstance(number, int) and 1 <= number <= size and number - 1 not in valid:
            valid.append(number - 1)
    return valid


def _user_message(query: Query, texts: Sequence[str]) -> str:
    passages = "\n\n".join(f"[{number}]\n{text}" for number, text in enumerate(texts, 1))
    return (f"# 패시지\n{passages}\n\n# 질문\n{query.text}\n\n"
            "# 요청\n질문에 답하는 근거를 담은 패시지 번호를 관련 높은 순서로 적는다.")
