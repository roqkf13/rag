"""공유 커널: 실행 지문(입력이 같으면 같은 값). 결과를 바꾸는 입력을 모두 넣어야 한다."""
import hashlib
from collections.abc import Iterable

FINGERPRINT_CHARS = 12


def fingerprint(parts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()[:FINGERPRINT_CHARS]
