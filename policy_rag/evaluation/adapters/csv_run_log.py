"""드리븐 어댑터: 실행 기록 CSV(덧붙이기만, utf-8-sig). 헤더가 다르면 쓰지 않고 멈춘다.

리더보드 점수는 나중에 알게 되므로 이 파일을 고치지 않고 `leaderboard.csv`(CsvLeaderboardLog)에 따로 덧붙인다.
"""
import csv
import json
from pathlib import Path

from policy_rag.evaluation.domain.model import Metrics, RunRecord

RUN_LOG_COLUMNS = (
    "run_id", "created_at", "preset", "change", "dev_mrr5", "dev_hit1", "dev_hit5", "dev_n",
    "holdout_mrr5", "holdout_hit1", "holdout_hit5", "holdout_n", "dev_strict_mrr5", "holdout_strict_mrr5",
    "extra_splits", "llm_calls", "llm_failures", "n_passages", "seconds", "passages_sha", "devset_sha", "config",
)


class CsvRunLog:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def append(self, record: RunRecord) -> None:
        exists = self._path.exists() and self._path.stat().st_size > 0
        if exists:
            with self._path.open(encoding="utf-8-sig", newline="") as file:
                header = tuple(next(csv.reader(file), ()))
            if header != RUN_LOG_COLUMNS:
                raise ValueError(f"{self._path} 헤더가 다르다 — 쓰지 않는다: {header}")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8-sig" if not exists else "utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=RUN_LOG_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow(_row(record))


    def rows(self) -> list[dict[str, str]]:
        if not self._path.exists():
            return []
        with self._path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))


def _row(record: RunRecord) -> dict[str, str]:
    return {
        "run_id": record.run_id, "created_at": record.created_at, "preset": record.preset,
        "change": record.change, **_metrics("dev", record.dev), **_metrics("holdout", record.holdout),
        "dev_strict_mrr5": _mrr(record.dev_strict), "holdout_strict_mrr5": _mrr(record.holdout_strict),
        "extra_splits": _extra(record.extra),
        "llm_calls": str(record.llm_calls), "llm_failures": str(record.llm_failures),
        "n_passages": str(record.n_passages),
        "seconds": f"{record.seconds:.1f}", "passages_sha": record.passages_sha,
        "devset_sha": record.devset_sha, "config": record.config,
    }


def _metrics(split: str, metrics: Metrics | None) -> dict[str, str]:
    if metrics is None:
        return {f"{split}_mrr5": "", f"{split}_hit1": "", f"{split}_hit5": "", f"{split}_n": ""}
    return {f"{split}_mrr5": f"{metrics.mrr5:.4f}", f"{split}_hit1": f"{metrics.hit1:.4f}",
            f"{split}_hit5": f"{metrics.hit5:.4f}", f"{split}_n": str(metrics.n)}


def _mrr(metrics: Metrics | None) -> str:
    return "" if metrics is None else f"{metrics.mrr5:.4f}"


def _extra(extra) -> str:
    if not extra:
        return ""
    return json.dumps({split: {"mrr5": round(m.mrr5, 4), "hit1": round(m.hit1, 4), "hit5": round(m.hit5, 4), "n": m.n}
                       for split, m in extra.items()}, ensure_ascii=False, sort_keys=True)
