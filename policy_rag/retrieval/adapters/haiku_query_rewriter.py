"""드리븐 어댑터(ACL): Haiku로 일상 표현 질문을 약관 용어 검색어로 바꾼다(질의 재작성).

기법: 섹션 구조 system(고정, 캐시) + user는 질문만 + 구조화 출력(핵심 용어 → 검색어 문장).
예시는 평가셋·대회 질문에서 가져오지 않은 일반 규칙만 쓴다(평가셋에 끼워 맞추지 않게).
"""
from typing import Protocol

MAX_TOKENS = 800  # thinking 포함 상한

SYSTEM = """# 역할
너는 보험 약관 검색어를 만드는 사람이다.

# 작업
가입자가 일상 표현으로 쓴 질문을, 보험 약관 본문에 실제로 쓰였을 법한 용어로 바꾼 검색어로 만든다.

# 규칙
1. 질문의 뜻을 바꾸거나 질문에 없는 조건·숫자를 지어내지 않는다.
2. 일상 표현은 약관 용어로 바꾼다(예: 돈을 받다 → 보험금 지급, 병원에 다니다 → 치료·진단확정).
3. 질문에 특약 이름이 있으면 그대로 넣는다.
4. keywords에는 약관에서 찾을 핵심 용어를 2개에서 6개, query에는 그 용어로 다시 쓴 한 문장(80자 이내)을 적는다.

# 출력
keywords를 먼저 정하고 query를 쓴다."""

SCHEMA = {
    "type": "object",
    "properties": {"keywords": {"type": "array", "items": {"type": "string"}}, "query": {"type": "string"}},
    "required": ["keywords", "query"],
    "additionalProperties": False,
}


class JsonCompleter(Protocol):
    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int) -> dict | None: ...


class HaikuQueryRewriter:
    def __init__(self, llm: JsonCompleter) -> None:
        self._llm = llm

    def rewrite(self, question: str) -> str | None:
        reply = self._llm.complete_json(SYSTEM, f"# 질문\n{question}", SCHEMA, MAX_TOKENS)
        if not reply:
            return None
        keywords = [str(k).strip() for k in reply.get("keywords", []) if str(k).strip()]
        text = " ".join([str(reply.get("query", "")).strip(), *keywords]).strip()
        return text or None
