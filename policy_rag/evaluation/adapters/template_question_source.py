"""드리븐 어댑터: 대회 submission_template.json에서 {id: 질문}을 읽는다(파일 순서 유지)."""
import json
from pathlib import Path


class TemplateQuestionSource:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def load(self) -> dict[str, str]:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        return {row["id"]: row["question"] for row in data["results"]}
