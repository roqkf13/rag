"""Haiku 요청을 동시에 보내 캐시를 미리 채운다(⚠ 2026-12-02 초안 — 아직 한 번도 돌려 보지 않음).

실제 코드(프리셋)가 보낼 요청을 그대로 받아 적은 뒤(녹음기), 여러 개를 동시에 보낸다. 같은 요청은 캐시 열쇠가 같으므로,
그다음 `run.py eval ...`은 캐시만 읽어 빨리 끝나고 결과도 순차로 보낸 것과 같다(재현성 유지).

사용: .venv/bin/python artifacts/analysis/2026-12-02/prefetch_concurrent.py <프리셋> <나눔,...|contest> [표본,...] [동시 수]
  예: ... prefetch_concurrent.py haiku-high contest 0,1 8
      ... prefetch_concurrent.py haiku-high dev_long,dev_long2 0,1 8
대회 질문(contest)은 Anthropic API로 나간다 — 사용자가 Haiku 후보에 한해 허락했다(`--allow-external-llm`과 같은 판단).
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from policy_rag.bootstrap import App  # noqa: E402
from policy_rag.presets import PRESETS  # noqa: E402
from policy_rag.shared.adapters.llm_cache import CachedHaiku  # noqa: E402
from policy_rag.shared.adapters.settings import load_api_key  # noqa: E402


class Recorder:
    """CachedHaiku 대신 끼워 요청만 받아 적는다(None을 돌려줘 재순위기는 원래 순서로 넘어간다)."""

    def __init__(self):
        self.requests = []
        self.stats = {}

    def complete_json(self, system, user, schema, max_tokens):
        self.requests.append((system, user, schema, max_tokens))
        return None


def main() -> None:
    preset, splits = sys.argv[1], sys.argv[2].split(",")
    samples = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0").split(",")]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    effort = PRESETS[preset]["llm_effort"]
    app = App(ROOT)
    recorder = Recorder()
    app._llms[effort] = recorder  # 프리셋이 쓸 Haiku 자리에 녹음기를 끼운다
    retriever = app.prepare(preset).retriever
    for split in splits:
        questions = (list(app.load_contest_questions().run().values()) if split == "contest"
                     else [item.question for item in app.load_eval_set().run(split)])
        for question in questions:
            retriever.run(question)
    unique = list(dict.fromkeys((s, u, repr(sc), m) for s, u, sc, m in recorder.requests))
    print(f"받아 적은 요청 {len(recorder.requests)}개(겹침 뺀 {len(unique)}개) × 표본 {samples} · 동시 {workers}")
    api_key = load_api_key(ROOT / ".env")
    llms = {s: CachedHaiku(ROOT / "artifacts" / "llm_cache", api_key=api_key, effort=effort, sample=s) for s in samples}
    by_key = {(s, u, repr(sc), m): (s, u, sc, m) for s, u, sc, m in recorder.requests}
    jobs = [(llms[sample], by_key[key]) for sample in samples for key in unique]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: job[0].complete_json(*job[1]), jobs))
    print(f"보낸 일 {len(jobs)}개 · 응답 없음 {sum(r is None for r in results)}개 · {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
