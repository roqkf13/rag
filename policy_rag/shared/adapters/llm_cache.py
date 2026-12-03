"""공유 드리븐 어댑터: Claude Haiku 호출 + 파일 캐시.

- 같은 (모델·system·user·스키마·max_tokens·effort) 요청은 캐시 파일에서 돌려준다 → 재실행해도 같은 결과(재현성).
- 구조화 출력(JSON Schema)으로 받고, 거절·잘림·JSON 오류는 None으로 돌려준다(실패 수를 센다).
- API 오류(연결·속도 제한 등)는 캐시하지 않는다(일시적이므로).
"""
import hashlib
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

import anthropic

MODEL = "claude-haiku-5-5"  # 규칙: API 키로 호출할 때는 하이쿠만
DEFAULT_EFFORT = "low"
SECRET_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")
MAX_ERROR_CHARS = 300


def mask_secrets(text: str, extra: Iterable[str] = ()) -> str:
    masked = SECRET_PATTERN.sub("sk-ant-***", text)
    for secret in extra:
        if secret:
            masked = masked.replace(secret, "***")
    return masked[:MAX_ERROR_CHARS]


class CachedHaiku:
    def __init__(self, cache_dir: Path, api_key: str | None = None, client=None,
                 effort: str = DEFAULT_EFFORT, sample: int = 0) -> None:
        """sample: 0이면 기본 캐시, 1 이상이면 같은 요청의 다른 표본(캐시 키에만 붙고 API 요청은 같다)."""
        self._cache_dir = Path(cache_dir)
        self._api_key = api_key
        self._client = client or anthropic.Anthropic(api_key=api_key, max_retries=4, timeout=120.0)
        self._effort = effort
        self._sample = sample
        self.stats = {"api_calls": 0, "cache_hits": 0, "failures": 0, "input_tokens": 0, "output_tokens": 0,
                      "cache_read_tokens": 0, "cache_write_tokens": 0}
        self.last_error: str | None = None

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int) -> dict | None:
        request = {"model": MODEL, "system": system, "user": user, "schema": schema,
                   "max_tokens": max_tokens, "effort": self._effort}
        if self._sample:
            request["sample"] = self._sample  # 0이면 넣지 않아 기존 캐시 키가 그대로 맞는다
        path = self._cache_dir / f"{_digest(request)}.json"
        if path.exists():
            self.stats["cache_hits"] += 1
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            record = self._call(system, user, schema, max_tokens)
            if record is None:
                return None
            _write_atomic(path, record)
        return self._parse(record)

    def _call(self, system: str, user: str, schema: dict, max_tokens: int) -> dict | None:
        try:
            response = self._client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_config={"format": {"type": "json_schema", "schema": schema}, "effort": self._effort},
            )
        except anthropic.APIError as error:
            self.stats["failures"] += 1
            self.last_error = mask_secrets(f"{type(error).__name__}: {error}", extra=(self._api_key or "",))
            return None
        self.stats["api_calls"] += 1
        usage = response.usage
        self.stats["input_tokens"] += usage.input_tokens
        self.stats["output_tokens"] += usage.output_tokens
        self.stats["cache_read_tokens"] += usage.cache_read_input_tokens or 0
        self.stats["cache_write_tokens"] += usage.cache_creation_input_tokens or 0
        text = next((block.text for block in response.content if block.type == "text"), "")
        return {"text": text, "stop_reason": response.stop_reason}

    def _parse(self, record: dict) -> dict | None:
        if record.get("stop_reason") != "end_turn":
            self.stats["failures"] += 1
            self.last_error = f"stop_reason={record.get('stop_reason')}"
            return None
        try:
            return json.loads(record["text"])
        except (json.JSONDecodeError, KeyError):
            self.stats["failures"] += 1
            self.last_error = "JSON 파싱 실패"
            return None


def _digest(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _write_atomic(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


# Claude Haiku 5.5 단가(USD / 100만 토큰, claude-api 스킬 표 2026-11-03 기준). 캐시 단가는 가정: 읽기 0.1배·쓰기 1.25배
PRICE_INPUT_PER_MTOK = 0.10
PRICE_OUTPUT_PER_MTOK = 0.50


def estimated_cost_usd(stats: dict) -> float:
    return (
        stats["input_tokens"] * PRICE_INPUT_PER_MTOK
        + stats["cache_read_tokens"] * PRICE_INPUT_PER_MTOK * 0.1
        + stats["cache_write_tokens"] * PRICE_INPUT_PER_MTOK * 1.25
        + stats["output_tokens"] * PRICE_OUTPUT_PER_MTOK
    ) / 1_000_000
