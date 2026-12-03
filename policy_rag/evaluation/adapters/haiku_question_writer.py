"""드리븐 어댑터(ACL): 약관 블록에서 Haiku로 (질문, 근거 원문)을 만든다.

기법: 섹션 구조 system(고정 텍스트, 캐시) + user는 발췌문 먼저·요청 마지막 + 구조화 출력(근거 → 질문 순서).
근거가 원문에 있는지는 유스케이스가 코드로 다시 확인한다.
"""
from typing import Protocol

from policy_rag.evaluation.domain.model import QUESTION_STYLES, SourceBlock

MAX_TOKENS = 2000  # thinking 포함 상한

SYSTEM = """# 역할
너는 보험 약관 검색 시스템을 평가할 질문을 만드는 출제자다.

# 작업
주어진 약관 발췌문 안의 한 구절로 답할 수 있는 질문 하나와, 그 답의 근거 구절을 만든다.

# 규칙
1. 근거(evidence)는 발췌문에서 연속된 구절을 한 글자도 바꾸지 말고 그대로 복사한다. 30~200자, 한두 문장. 표라면 한두 행.
2. 질문은 근거 구절을 읽어야만 답할 수 있을 만큼 구체적으로 쓴다. 근거가 여러 곳에 흔히 있는 일반 문구(「이 특약에 정하지 않은 사항은…」)는 고르지 않는다.
3. 질문은 근거의 표현을 그대로 베끼지 말고 자연스럽게 바꿔 말한다. 한 문장의 한국어 질문으로 쓴다.
4. 요청에 특약 이름을 넣으라고 하면 질문에 그 특약 이름을 그대로 넣는다(뒤의 괄호 「(무배당, 갱신형)」은 빼도 된다). 넣지 말라고 하면 어떤 특약 이름도 쓰지 않는다.
5. 발췌문이 목차·제목뿐이라 물을 거리가 없으면 question과 evidence를 빈 문자열로 둔다.

# 출력
evidence(근거 원문 복사)를 먼저 정하고, 그 근거로 답하는 question을 쓴다."""

# 긴 근거 모드: 실제 대회 질문처럼 두 가지를 함께 묻고, 근거가 여러 문장에 걸치게 한다(짧은 모드 SYSTEM은 바꾸지 않는다 — 캐시·재현).
SYSTEM_LONG = SYSTEM.replace(
    "1. 근거(evidence)는 발췌문에서 연속된 구절을 한 글자도 바꾸지 말고 그대로 복사한다. 30~200자, 한두 문장. 표라면 한두 행.",
    "1. 근거(evidence)는 발췌문에서 연속된 2~3문장(120자에서 400자)을 한 글자도 바꾸지 말고 그대로 복사한다. 표라면 연속된 두세 행.",
).replace(
    "2. 질문은 근거 구절을 읽어야만 답할 수 있을 만큼 구체적으로 쓴다.",
    "2. 질문은 근거 안의 두 가지(예: 정의와 조건, 기간과 금액)를 한 문장으로 함께 묻고, 근거를 읽어야만 답할 수 있을 만큼 구체적으로 쓴다.",
)
assert SYSTEM_LONG != SYSTEM and "두 가지" in SYSTEM_LONG
# 실제 질문 모양 모드(2026-12-02): 약관을 안 읽은 가입자의 말투 · 약관 문구 옮기지 않기 · 질문 형태(한 가지/두 가지)는 요청에서 정한다.
# 대회 질문은 약관 문구를 그대로 쓴 비율이 0.21인데 짧은·긴 모드 질문은 0.36~0.43이었다.
SYSTEM_PLAIN = """# 역할
너는 보험 약관 검색 시스템을 평가할 질문을 만드는 출제자다. 질문은 약관을 읽어 본 적 없는 가입자가 상담 창구에서 묻는 말처럼 쓴다.

# 작업
주어진 약관 발췌문 안의 구절로 답할 수 있는 질문 하나와, 그 답의 근거 구절을 만든다.

# 규칙
1. 근거(evidence)는 발췌문에서 연속된 구절을 한 글자도 바꾸지 말고 그대로 복사한다. 길이는 요청을 따른다.
2. 질문은 근거를 읽어야만 답할 수 있을 만큼 구체적으로 쓴다. 근거가 여러 곳에 흔히 있는 일반 문구(「이 특약에 정하지 않은 사항은…」)는 고르지 않는다.
3. 질문에 약관의 표현을 옮기지 않는다. 발췌문에 있는 네 글자 이상 이어진 표현을 그대로 쓰지 말고, 약관 용어는 일상어로 바꾼다
   (예: 보험수익자 → 보험금 받을 사람, 납입최고 → 보험료 독촉, 계약의 부활 → 끊긴 보험 되살리기, 피보험자 → 보험 대상자, 해지환급금 → 해지하면 돌려받는 돈).
4. 질문은 50자 안팎의 한 문장 한국어 질문으로 쓴다. 답(숫자·기간·금액 등)을 질문에 미리 넣지 않는다.
5. 요청에 특약 이름을 넣으라고 하면 질문에 그 특약 이름을 그대로 넣는다(뒤의 괄호 「(무배당, 갱신형)」은 빼도 된다). 넣지 말라고 하면 어떤 특약 이름도 쓰지 않는다.
6. 발췌문이 목차·제목뿐이라 물을 거리가 없으면 question과 evidence를 빈 문자열로 둔다.

# 출력
evidence(근거 원문 복사)를 먼저 정하고, 그 근거로 답하는 question을 쓴다."""
PLAIN_ONE = "한 가지만 묻는다. 근거는 30~200자, 한두 문장(표라면 한두 행)."
PLAIN_TWO = "근거 안의 두 가지(예: 정의와 조건, 기간과 금액)를 한 문장으로 함께 묻는다. 근거는 연속된 2~3문장, 120~400자(표라면 두세 행)."
SYSTEMS = {"short": SYSTEM, "long": SYSTEM_LONG, "plain": SYSTEM_PLAIN}

SCHEMA = {
    "type": "object",
    "properties": {"evidence": {"type": "string"}, "question": {"type": "string"}},
    "required": ["evidence", "question"],
    "additionalProperties": False,
}


class JsonCompleter(Protocol):
    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int) -> dict | None: ...


class HaikuQuestionWriter:
    def __init__(self, llm: JsonCompleter, evidence: str = "short") -> None:
        if evidence not in SYSTEMS:
            raise ValueError(f"evidence={evidence!r}는 {tuple(SYSTEMS)} 중 하나")
        self._llm = llm
        self._system = SYSTEMS[evidence]
        self._plain = evidence == "plain"

    def write(self, source: SourceBlock, style: str, mention_rider: bool,
              two_part: bool = False) -> tuple[str, str] | None:
        """two_part는 실제 질문 모양(plain) 모드에서만 쓴다 — 다른 모드의 요청 글은 그대로(캐시·재현)."""
        shape = (PLAIN_TWO if two_part else PLAIN_ONE) if self._plain else None
        reply = self._llm.complete_json(self._system, _user_message(source, style, mention_rider, shape), SCHEMA, MAX_TOKENS)
        if not reply:
            return None
        question = str(reply.get("question", "")).strip()
        evidence = str(reply.get("evidence", "")).strip()
        return (question, evidence) if question and evidence else None


def _user_message(source: SourceBlock, style: str, mention_rider: bool, shape: str | None = None) -> str:
    rider_rule = (f"질문에 특약 이름 「{source.part.name}」을 넣는다." if mention_rider
                  else "질문에 특약 이름을 넣지 않는다.")
    return (
        "# 약관 발췌\n"
        f"부: {source.part.name}\n"
        f"조항: {source.article.title or '(제목 없음)'}\n"
        f"쪽: {source.block.page}\n\n"
        f"{source.block.text}\n\n"
        "# 요청\n"
        f"질문 유형: {style} — {QUESTION_STYLES[style]}\n"
        + (f"질문 형태: {shape}\n" if shape else "")
        + f"특약 이름: {rider_rule}"
    )
