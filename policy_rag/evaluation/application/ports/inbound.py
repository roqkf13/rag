"""평가 컨텍스트가 바깥에 약속하는 유스케이스(인바운드 포트)와 그 결과."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from policy_rag.evaluation.domain.model import EvalItem, Metrics, RunRecord
from policy_rag.policy.domain.model import Passage, PolicyDocument


@dataclass(frozen=True)
class RunStart:
    """실행 하나를 기록하기 위한 입력. inputs는 결과를 바꾸는 바깥 입력(코드·PDF·장치·설정 전체)의 지문."""

    preset: str
    config: Mapping[str, object]
    inputs: Mapping[str, str]
    passages: Sequence[Passage]
    items_by_split: Mapping[str, Sequence[EvalItem]]
    change: str
    seconds: float
    llm_calls: int = 0
    llm_failures: int = 0


@dataclass(frozen=True)
class DevSetBuild:
    dev: list[EvalItem]
    holdout: list[EvalItem]
    discarded: int  # 질문을 못 만들었거나 근거가 원문에 없어 버린 수


class BuildDevSetPort(Protocol):
    def run(self, document: PolicyDocument, n_dev: int, n_holdout: int, seed: int) -> DevSetBuild: ...


class BuildEvalSetPort(Protocol):
    def run(self, document: PolicyDocument, name: str, n: int, seed: int,
            exclude: Sequence[EvalItem] = (), style: str | None = None,
            min_block_chars: int = 80, exclude_by: str = "page") -> tuple[list[EvalItem], int]: ...


class StartRunPort(Protocol):
    def run(self, start: RunStart) -> RunRecord: ...


class LoadEvalSetPort(Protocol):
    def run(self, split: str) -> list[EvalItem]: ...


class LoadContestQuestionsPort(Protocol):
    def run(self) -> dict[str, str]: ...


class EvaluateRunPort(Protocol):
    def run(self, record: RunRecord, items_by_split: Mapping[str, Sequence[EvalItem]],
            predictions_by_split: Mapping[str, Mapping[str, Sequence[Passage]]]) -> dict[str, Metrics]: ...


class ExportSubmissionPort(Protocol):
    def run(self, run_id: str, questions: Mapping[str, str], contexts: Mapping[str, Sequence[str]]) -> str: ...


class RecordLeaderboardPort(Protocol):
    def run(self, run_id: str, mrr5: float, hit1: float, hit5: float) -> None: ...


class ReadRunTablePort(Protocol):
    def run(self) -> list[dict[str, str]]: ...


class AugmentEvalSetPort(Protocol):
    def run(self, document: PolicyDocument, source: str, target: str) -> tuple[list[EvalItem], int]: ...
