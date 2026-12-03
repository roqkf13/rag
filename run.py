"""실행 입구: `.venv/bin/python run.py <명령> ...` (명령 목록은 `--help`)."""
import sys

from policy_rag.entrypoints.cli import main

if __name__ == "__main__":
    sys.exit(main())
