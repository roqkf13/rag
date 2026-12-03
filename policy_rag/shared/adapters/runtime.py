"""공유 드리븐 어댑터: 실행 지문에 넣을 바깥 입력(파일·코드·장치)을 잰다."""
import hashlib
from pathlib import Path

import torch

from policy_rag.shared.domain.fingerprint import FINGERPRINT_CHARS, fingerprint


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:FINGERPRINT_CHARS]


def tree_sha(root: Path, pattern: str = "*.py") -> str:
    """root 아래 pattern 파일들의 (상대 경로, 내용) 지문. 주석 한 줄만 바뀌어도 달라진다."""
    root = Path(root)
    files = sorted(path for path in root.rglob(pattern) if "__pycache__" not in path.parts)
    return fingerprint(part for path in files
                       for part in (str(path.relative_to(root)), path.read_text(encoding="utf-8")))


def device_description() -> str:
    """임베딩·재순위 어댑터가 쓰는 장치와 정밀도(GPU면 fp16)."""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)} fp16 torch {torch.__version__}"
    return f"cpu fp32 torch {torch.__version__}"
