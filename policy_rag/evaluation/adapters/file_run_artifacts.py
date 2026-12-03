"""드리븐 어댑터: 실행별 파일을 `<runs>/<run_id>/<이름>`에 쓴다."""
from pathlib import Path


class FileRunArtifacts:
    def __init__(self, runs_dir: Path) -> None:
        self._runs_dir = Path(runs_dir)

    def save_text(self, run_id: str, name: str, text: str) -> str:
        path = self._runs_dir / run_id / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return str(path)
