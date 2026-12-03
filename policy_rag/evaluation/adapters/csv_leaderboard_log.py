"""드리븐 어댑터: 리더보드 점수 CSV(덧붙이기만, utf-8-sig). 사용자가 사이트에서 확인한 점수를 run_id와 함께 남긴다."""
import csv
from pathlib import Path

from policy_rag.evaluation.domain.model import Metrics

LEADERBOARD_COLUMNS = ("run_id", "submitted_at", "lb_mrr5", "lb_hit1", "lb_hit5")


class CsvLeaderboardLog:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def append(self, run_id: str, metrics: Metrics, submitted_at: str) -> None:
        exists = self._path.exists() and self._path.stat().st_size > 0
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8" if exists else "utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=LEADERBOARD_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow({"run_id": run_id, "submitted_at": submitted_at, "lb_mrr5": f"{metrics.mrr5:.4f}",
                             "lb_hit1": f"{metrics.hit1:.4f}", "lb_hit5": f"{metrics.hit5:.4f}"})

    def rows(self) -> list[dict[str, str]]:
        if not self._path.exists():
            return []
        with self._path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
