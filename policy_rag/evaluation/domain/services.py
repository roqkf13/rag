"""평가 컨텍스트의 도메인 서비스: 근거 판정과 지표 계산(대회 채점 규칙 복제)."""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, field

from policy_rag.evaluation.domain.model import HIT_THRESHOLD, EvalItem, Evidence, Metrics, SourceBlock
from policy_rag.policy.domain.model import BlockKind, PartKind, PolicyDocument
from policy_rag.shared.domain.contest_rules import TOP_K
from policy_rag.shared.domain.text import bigram_coverage, normalize


@dataclass(frozen=True)
class EvidenceJudge:
    """패시지 하나가 근거를 담았는지 판정한다."""

    threshold: float = HIT_THRESHOLD

    def coverage(self, passage: str, evidence: Evidence) -> float:
        return bigram_coverage(passage, evidence.text)

    def is_hit(self, passage: str, evidences: Sequence[Evidence]) -> bool:
        return any(self.coverage(passage, evidence) >= self.threshold for evidence in evidences)


@dataclass(frozen=True)
class MetricsCalculator:
    """문항별 순위 목록에서 MRR@5·Hit@1·Hit@5를 계산한다."""

    judge: EvidenceJudge = field(default_factory=EvidenceJudge)

    def calculate(
        self, ranked: Mapping[str, Sequence[str]], items: Sequence[EvalItem]
    ) -> tuple[Metrics, dict[str, int | None]]:
        first_hit = {item.id: self._first_hit_rank(ranked.get(item.id, ()), item) for item in items}
        n = len(items)
        if n == 0:
            return Metrics(mrr5=0.0, hit1=0.0, hit5=0.0, n=0), first_hit
        ranks = list(first_hit.values())
        return (
            Metrics(
                mrr5=sum(1 / r for r in ranks if r) / n,
                hit1=sum(1 for r in ranks if r == 1) / n,
                hit5=sum(1 for r in ranks if r) / n,
                n=n,
            ),
            first_hit,
        )

    def _first_hit_rank(self, passages: Sequence[str], item: EvalItem) -> int | None:
        for rank, passage in enumerate(passages[:TOP_K], 1):
            if self.judge.is_hit(passage, item.evidences):
                return rank
        return None


MIN_SOURCE_BLOCK_CHARS = 80  # 이보다 짧은 블록은 질문거리가 모자라 표집하지 않는다
GENERAL_STYLES = ("일상 표현", "숫자·기간", "조건·예외")
TABLE_STYLE = "분류표"
RIDER_STYLE = "특약 지정"


class DevSetSampler:
    """부별 본문 크기에 비례해(부마다 최소 1개) 블록을 고정 시드로 뽑는다. 목차·짧은 블록은 뺀다."""

    def sample(self, document: PolicyDocument, n: int, seed: int,
               exclude: AbstractSet[tuple[str, int]] = frozenset(),
               min_block_chars: int = MIN_SOURCE_BLOCK_CHARS,
               exclude_evidence: Sequence[str] = ()) -> list[SourceBlock]:
        """exclude: 이미 쓴 (부 이름, 쪽) — 그 쪽의 블록은 뽑지 않는다(평가셋끼리 겹치지 않게).
        exclude_evidence: 이 근거들이 들어 있는 블록만 뺀다(쪽 단위보다 덜 빼서 표집 풀이 덜 마른다)."""
        pools = _eligible_pools(document, exclude, min_block_chars, [normalize(e) for e in exclude_evidence if normalize(e)])
        quotas = _quotas([len(pool) for pool in pools],
                         [sum(len(s.block.text) for s in pool) for pool in pools], n)
        rng = random.Random(seed)
        chosen = [source for pool, quota in zip(pools, quotas) for source in rng.sample(pool, quota)]
        rng.shuffle(chosen)
        return chosen


def _eligible_pools(document: PolicyDocument, exclude: AbstractSet[tuple[str, int]],
                    min_block_chars: int = MIN_SOURCE_BLOCK_CHARS,
                    exclude_evidence: Sequence[str] = ()) -> list[list[SourceBlock]]:
    pools = []
    for part in document.parts:
        pool = [SourceBlock(part, article, block)
                for article in part.articles for block in article.blocks
                if block.kind is not BlockKind.TOC and len(block.text) >= min_block_chars
                and (part.name, block.page) not in exclude
                and not any(evidence in normalize(block.text) for evidence in exclude_evidence)]
        if pool:
            pools.append(pool)
    return pools


def _quotas(capacities: list[int], weights: list[int], n: int) -> list[int]:
    n = min(n, sum(capacities))
    quotas = [1 if n >= len(capacities) else 0 for _ in capacities]
    while sum(quotas) < n:
        remaining = n - sum(quotas)
        open_idx = [i for i, cap in enumerate(capacities) if quotas[i] < cap]
        total = sum(weights[i] for i in open_idx)
        shares = {i: remaining * weights[i] / total for i in open_idx}
        for i in open_idx:
            quotas[i] = min(capacities[i], quotas[i] + int(shares[i]))
        if sum(quotas) < n:
            for i in sorted(open_idx, key=lambda i: shares[i] - int(shares[i]), reverse=True):
                if sum(quotas) < n and quotas[i] < capacities[i]:
                    quotas[i] += 1
    return quotas


def assign_style(source: SourceBlock, index: int) -> tuple[str, bool]:
    """문항 순번에 따라 질문 유형과 특약명 언급 여부를 정한다."""
    if source.block.kind is BlockKind.TABLE:
        return TABLE_STYLE, False
    if source.part.kind is PartKind.RIDER:
        if index % 2 == 0:
            return RIDER_STYLE, True
        return GENERAL_STYLES[(index // 2) % len(GENERAL_STYLES)], False
    return GENERAL_STYLES[index % len(GENERAL_STYLES)], False


TWO_PART_STYLE = "복합 질문"
PLAIN_RIDER_NAMED = (1, 2, 3)  # 실제 질문 모양: 특약 블록(표 포함) 5개 중 이 순번(나머지)에 특약 이름 — 전체 약 27%(대회 질문 실측)
PLAIN_TWO_PART_EVERY = 3  # 실제 질문 모양: 이 수마다 한 문항은 두 가지를 묻는다(대회 질문 약 31%)
PLAIN_MAX_LITERAL = 0.30  # 실제 질문 모양: 질문의 약관 문구 비율(특약 이름 제외) 상한(대회 질문 평균 0.21)


def assign_plain_styles(sources: Sequence[SourceBlock]) -> list[tuple[str, bool, bool]]:
    """실제 대회 질문 모양으로 문항마다 (유형, 특약 이름 언급, 두 가지 묻기)를 정한다.

    유형은 assign_style을 따르되, 특약 블록은 표까지 세어 5개 중 3개에 특약 이름을 넣는다(표는 유형 「분류표」 유지).
    """
    plans: list[tuple[str, bool, bool]] = []
    rider_seen = 0
    for index, source in enumerate(sources):
        style, mention = assign_style(source, index)
        if source.part.kind is PartKind.RIDER:
            rider_seen += 1
            mention = rider_seen % 5 in PLAIN_RIDER_NAMED
            if source.block.kind is not BlockKind.TABLE:
                style = RIDER_STYLE if mention else GENERAL_STYLES[rider_seen % len(GENERAL_STYLES)]
        plans.append((style, mention, index % PLAIN_TWO_PART_EVERY == PLAIN_TWO_PART_EVERY - 1))
    return plans


class LiteralnessMeter:
    """질문이 약관 문구를 그대로 쓴 정도: 정규화한 질문의 네 글자 묶음 중 약관 본문(목차 제외)에 똑같이 있는 비율."""

    GRAM = 4

    def __init__(self, document: PolicyDocument) -> None:
        body = normalize("\n".join(part_bodies(document).values()))
        self._grams = {body[i : i + self.GRAM] for i in range(len(body) - self.GRAM + 1)}

    def ratio(self, question: str, ignore: Sequence[str] = ()) -> float:
        """ignore: 재기 전에 질문에서 지울 글(예: 특약 이름 — 이름은 실제 질문도 그대로 쓴다). 잴 묶음이 없으면 1.0."""
        for text in ignore:
            if text:
                question = question.replace(text, "")
        text = normalize(question)
        grams = [text[i : i + self.GRAM] for i in range(len(text) - self.GRAM + 1)]
        return sum(g in self._grams for g in grams) / len(grams) if grams else 1.0


EQUIVALENT_FINE_STEP = 4  # 세밀 탐색 보폭(글자)


@dataclass(frozen=True)
class EquivalentClauseFinder:
    """근거와 거의 같은 구간(같은 조항의 다른 부 판)을 다른 부의 본문에서 찾는다.

    대회 규칙 「특약 이름이 없는 질문은 똑같은 조항이 여러 곳에 있으면 모두 정답」을 평가셋에 반영하는 데 쓴다.
    threshold: 근거 bigram이 이 비율 이상 담긴 구간만 같은 조항으로 본다. 부마다 가장 잘 맞는 구간 하나.
    """

    threshold: float = 0.8

    def find(self, evidence: str, part_texts: Mapping[str, str], exclude_part: str | None) -> dict[str, str]:
        found: dict[str, str] = {}
        for part, body in part_texts.items():
            if part == exclude_part or not body:
                continue
            window = self._best_window(evidence, body)
            if window is not None:
                found[part] = window
        return found

    def _best_window(self, evidence: str, body: str) -> str | None:
        size = len(evidence)
        best_coverage, best_text = 0.0, None
        for chunk_start in range(0, max(1, len(body) - size + 1), max(1, size // 2)):
            if bigram_coverage(body[chunk_start : chunk_start + 2 * size], evidence) < self.threshold:
                continue
            last = min(chunk_start + size, len(body) - size)
            for start in range(chunk_start, last + 1, EQUIVALENT_FINE_STEP):
                window = body[start : start + size]
                coverage = bigram_coverage(window, evidence)
                if coverage > best_coverage:
                    best_coverage, best_text = coverage, window
        return best_text if best_coverage >= self.threshold else None


def part_bodies(document: PolicyDocument) -> dict[str, str]:
    """부마다 본문(목차 제외)을 이어 붙인 텍스트."""
    bodies = {}
    for part in document.parts:
        texts = [block.text for article in part.articles for block in article.blocks if block.kind is not BlockKind.TOC]
        bodies[part.name] = "\n".join(texts)
    return bodies
