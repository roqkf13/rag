"""드리븐 어댑터: 평가 문항을 `<디렉터리>/<이름>.jsonl`로 저장·복원한다."""
from collections.abc import Sequence
from pathlib import Path

from policy_rag.evaluation.domain.model import EvalItem, Evidence
from policy_rag.shared.adapters.jsonl import read_jsonl, write_jsonl


class JsonlEvalSetRepository:
    def __init__(self, directory: Path) -> None:
        self._directory = Path(directory)

    def path(self, name: str) -> Path:
        return self._directory / f"{name}.jsonl"

    def save(self, name: str, items: Sequence[EvalItem]) -> None:
        write_jsonl(self.path(name), (
            {"id": i.id, "question": i.question, "evidences": [e.text for e in i.evidences], "part": i.part,
             "style": i.style, "src_page": i.src_page, "part_name_src": i.part_name_src}
            for i in items
        ))

    def load(self, name: str) -> list[EvalItem]:
        return [EvalItem(id=r["id"], question=r["question"], evidences=tuple(Evidence(t) for t in r["evidences"]),
                         part=r["part"], style=r["style"], src_page=r["src_page"], part_name_src=r["part_name_src"])
                for r in read_jsonl(self.path(name))]
