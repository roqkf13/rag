"""약관 컨텍스트의 유스케이스(인바운드 포트 구현)."""
from collections.abc import Sequence

from policy_rag.policy.application.ports.outbound import PdfReader, PolicyRepository
from policy_rag.policy.domain.model import Passage, PolicyDocument, SegmentationPolicy
from policy_rag.policy.domain.services import PassageExpander, PassageSegmenter, StructureInterpreter


class InterpretPolicy:
    """PDF를 읽어 약관 구조로 해석하고 저장한다."""

    def __init__(self, reader: PdfReader, repository: PolicyRepository,
                 interpreter: StructureInterpreter | None = None) -> None:
        self._reader = reader
        self._repository = repository
        self._interpreter = interpreter or StructureInterpreter()

    def run(self, path: str) -> PolicyDocument:
        lines = self._reader.read_lines(path)
        outline = self._reader.read_outline(path)
        document = self._interpreter.interpret(lines, outline)
        self._repository.save(document)
        return document


class SegmentPassages:
    """저장된 약관을 패시지로 나눈다."""

    def __init__(self, repository: PolicyRepository, segmenter: PassageSegmenter | None = None) -> None:
        self._repository = repository
        self._segmenter = segmenter or PassageSegmenter()

    def run(self, policy: SegmentationPolicy) -> list[Passage]:
        return self._segmenter.segment(self._repository.load(), policy)


class ExpandPassages:
    """고른 패시지를 같은 부의 앞뒤 원문으로 target_len까지 넓힌다. 약관은 처음 부를 때 한 번만 읽는다."""

    def __init__(self, repository: PolicyRepository, target_len: int, before_ratio: float = 0.5) -> None:
        self._repository = repository
        self._target_len = target_len
        self._before_ratio = before_ratio
        self._expander: PassageExpander | None = None

    def run(self, passages: Sequence[Passage]) -> list[Passage]:
        if self._expander is None:
            self._expander = PassageExpander(self._repository.load(), self._target_len, self._before_ratio)
        return [self._expander.expand(passage) for passage in passages]
