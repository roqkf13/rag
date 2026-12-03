"""공유 커널: 대회 채점과 같은 방식의 텍스트 정규화와 글자 bigram.

채점 규칙(대회 안내): NFKC 정규화 → 공백·문장부호 제거 → 글자 2-gram.
채점(evaluation)과 중복 제거(retrieval)가 같은 규칙을 써야 해서 공유 커널에 둔다.
"""
from collections import Counter
import unicodedata


def normalize(text: str) -> str:
    """NFKC로 바꾸고 글자·숫자만 남긴다(공백·문장부호·기호 제거)."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def bigrams(text: str) -> Counter[str]:
    """정규화한 텍스트의 글자 2-gram 개수."""
    normalized = normalize(text)
    return Counter(normalized[i : i + 2] for i in range(len(normalized) - 1))


def bigram_coverage(container: str, target: str) -> float:
    """target의 bigram 중 container에 든 비율(중복 개수 반영). target bigram이 없으면 0."""
    target_grams = bigrams(target)
    total = sum(target_grams.values())
    if total == 0:
        return 0.0
    container_grams = bigrams(container)
    covered = sum(min(count, container_grams[gram]) for gram, count in target_grams.items())
    return covered / total
