"""평가 컨텍스트의 도메인 모델: 근거·평가 문항·제출·평가 결과."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from policy_rag.policy.domain.model import Article, Block, Part
from policy_rag.shared.domain.contest_rules import MAX_PASSAGE_CHARS, TOP_K
from policy_rag.shared.domain.text import bigrams

HIT_THRESHOLD = 0.7  # 근거 bigram 중 패시지에 든 비율이 이 값 이상이면 정답
MAX_SUBMISSION_BYTES = 3_000_000  # 제출 파일 크기 상한

# 대회 안내(2주차 강의자료 「평가셋과 질문 유형」)의 질문 유형과 그 예시
QUESTION_STYLES: dict[str, str] = {
    "일상 표현": "약관 용어 대신 일반인이 쓰는 말로 묻는다. 예: 「은행에서 보험료를 냈는데 영수증을 못 받았어요」",
    "특약 지정": "특약 이름을 넣어 그 특약의 내용을 묻는다. 예: 「표준하체인수특약의 삭감 기간 중 사고는?」",
    "숫자·기간": "숫자·기간·금액·비율·횟수를 묻는다. 예: 「청약 철회 후 환급까지 며칠?」",
    "조건·예외": "조건·예외·제한·인정 여부를 묻는다. 예: 「저절로 빠진 이도 장해로 인정하나요?」",
    "분류표": "표의 항목·코드·등급·지급률을 묻는다. 예: 「배꼽 부위 탈장의 분류코드는?」",
    "복합 질문": "근거 안의 두 가지를 한 문장으로 함께 묻는다. 예: 「보장이 시작되는 날은 언제이고, 그 전에 진단받은 병은 어떻게 되나요?」",
}


@dataclass(frozen=True)
class SourceBlock:
    """개발 문항을 만들 원천(값 객체): 어느 부·조항의 어느 블록인가."""

    part: Part
    article: Article
    block: Block


@dataclass(frozen=True)
class Evidence:
    """정답 근거 문장(값 객체). 정규화 뒤 bigram이 하나 이상 있어야 한다."""

    text: str

    def __post_init__(self) -> None:
        if not bigrams(self.text):
            raise ValueError(f"근거에 글자 bigram이 없다: {self.text!r}")


@dataclass(frozen=True)
class EvalItem:
    """평가 문항(엔티티, 식별자 = id)."""

    id: str
    question: str
    evidences: tuple[Evidence, ...]
    part: str | None  # 질문이 이름으로 가리키는 특약(없으면 None)
    style: str
    src_page: int
    part_name_src: str = ""  # 근거를 뽑은 부(질문이 이름을 대지 않아도 기록)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("평가 문항 id가 비어 있다")
        if not self.question.strip():
            raise ValueError(f"{self.id}: 질문이 비어 있다")
        if not self.evidences:
            raise ValueError(f"{self.id}: 근거가 하나도 없다")


@dataclass(frozen=True)
class Metrics:
    """평가 결과(값 객체)."""

    mrr5: float
    hit1: float
    hit5: float
    n: int

    def __post_init__(self) -> None:
        for name in ("mrr5", "hit1", "hit5"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}={value}는 0~1 밖이다")
        if self.n < 0:
            raise ValueError(f"n={self.n}은 음수다")


@dataclass(frozen=True)
class Submission:
    """제출(애그리거트 루트). 대회 형식 규칙을 어긴 제출은 만들어지지 않는다."""

    entries: tuple[tuple[str, tuple[str, ...]], ...]

    @classmethod
    def create(cls, entries: Mapping[str, Sequence[str]], expected_ids: Sequence[str]) -> Submission:
        problems = _missing_or_unknown(entries, expected_ids)
        for qid in expected_ids:
            if qid in entries:
                problems.extend(_context_problems(qid, entries[qid]))
        if problems:
            raise ValueError("제출 규칙 위반: " + "; ".join(problems))
        return cls(tuple((qid, tuple(entries[qid])) for qid in expected_ids))

    def to_json(self, questions: Mapping[str, str] | None = None) -> str:
        results = []
        for qid, contexts in self.entries:
            row: dict[str, object] = {"id": qid}
            if questions and qid in questions:
                row["question"] = questions[qid]
            row["contexts"] = list(contexts)
            results.append(row)
        body = json.dumps({"results": results}, ensure_ascii=False, indent=1)
        size = len(body.encode("utf-8"))
        if size > MAX_SUBMISSION_BYTES:
            raise ValueError(f"제출 파일 {size:,}B가 {MAX_SUBMISSION_BYTES:,}B를 넘는다")
        return body


def _missing_or_unknown(entries: Mapping[str, Sequence[str]], expected_ids: Sequence[str]) -> list[str]:
    expected = set(expected_ids)
    problems = [f"{qid}: 누락" for qid in expected_ids if qid not in entries]
    problems += [f"{qid}: 모르는 id" for qid in sorted(set(entries) - expected)]
    return problems


def _context_problems(qid: str, contexts: Sequence[str]) -> list[str]:
    if not 1 <= len(contexts) <= TOP_K:
        return [f"{qid}: 패시지 {len(contexts)}개(1~{TOP_K}개여야 한다)"]
    problems = []
    for rank, passage in enumerate(contexts, 1):
        if not passage.strip():
            problems.append(f"{qid}: {rank}위 패시지가 비어 있다")
        elif len(passage) > MAX_PASSAGE_CHARS:
            problems.append(f"{qid}: {rank}위 패시지 {len(passage)}자(>{MAX_PASSAGE_CHARS})")
    return problems


@dataclass(frozen=True)
class RunRecord:
    """실행 기록(엔티티, 식별자 = run_id). 덧붙이기만 하고 고치지 않는다."""

    run_id: str
    created_at: str
    change: str
    preset: str
    config: str
    passages_sha: str
    devset_sha: str
    n_passages: int
    seconds: float
    dev: Metrics | None = None
    holdout: Metrics | None = None
    dev_strict: Metrics | None = None  # 특약 지정 문항은 그 특약 패시지만 정답으로 친 지표(대회 규칙)
    holdout_strict: Metrics | None = None
    llm_calls: int = 0  # 이 실행에서 LLM(Haiku)을 실제로 부른 횟수
    llm_failures: int = 0  # 거절·잘림·JSON 오류·API 오류 수(0이 아니면 결과를 믿지 않는다)
    extra: Mapping[str, Metrics] = field(default_factory=dict)  # dev·holdout 말고 다른 평가셋(holdout2 등)

    def __post_init__(self) -> None:
        if not self.change.strip():
            raise ValueError(f"{self.run_id}: 이번에 바꾼 것(change)이 비어 있다")
