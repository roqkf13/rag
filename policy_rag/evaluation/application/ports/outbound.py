"""평가 컨텍스트가 바깥에 바라는 것(아웃바운드 포트)."""
from collections.abc import Sequence
from typing import Protocol

from policy_rag.evaluation.domain.model import EvalItem, Metrics, RunRecord, SourceBlock


class QuestionWriter(Protocol):
    def write(self, source: SourceBlock, style: str, mention_rider: bool,
              two_part: bool = False) -> tuple[str, str] | None:
        """(질문, 근거 원문)을 돌려준다. 만들 수 없으면 None. two_part: 두 가지를 함께 묻게 한다(실제 질문 모양)."""
        ...


class EvalSetRepository(Protocol):
    def save(self, name: str, items: Sequence[EvalItem]) -> None: ...

    def load(self, name: str) -> list[EvalItem]: ...


class RunLog(Protocol):
    def append(self, record: RunRecord) -> None:
        """헤더가 다르면 쓰지 않고 예외."""
        ...


class RunArtifacts(Protocol):
    def save_text(self, run_id: str, name: str, text: str) -> str:
        """실행 폴더에 파일을 쓰고 경로를 돌려준다."""
        ...


class QuestionSource(Protocol):
    def load(self) -> dict[str, str]:
        """대회 질문 {id: 질문}(제출 순서)."""
        ...


class RunHistory(Protocol):
    def rows(self) -> list[dict[str, str]]: ...


class LeaderboardLog(Protocol):
    def append(self, run_id: str, metrics: Metrics, submitted_at: str) -> None: ...

    def rows(self) -> list[dict[str, str]]: ...
