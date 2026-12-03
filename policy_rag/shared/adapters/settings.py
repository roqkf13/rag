"""공유 드리븐 어댑터: 환경 설정 읽기. 셸 환경변수가 .env보다 먼저다."""
import os
from pathlib import Path

from dotenv import dotenv_values

API_KEY_NAME = "CLAUDE_API_KEY"


def load_api_key(env_file: Path) -> str | None:
    return os.environ.get(API_KEY_NAME) or dotenv_values(env_file).get(API_KEY_NAME)
