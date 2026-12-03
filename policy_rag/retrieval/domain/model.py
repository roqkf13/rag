"""검색 컨텍스트의 도메인 모델: 질문·후보·검색 설정."""
from __future__ import annotations

from dataclasses import dataclass

from policy_rag.shared.domain.contest_rules import TOP_K

RIDER_MODES = (None, "filter", "prefer")
DEDUP_MODES = ("symmetric", "contained")
WIDEN_STAGES = ("final", "candidates")


@dataclass(frozen=True)
class Query:
    """질문(값 객체). rider는 질문이 이름으로 가리키는 부(특약·주계약), 없으면 None."""

    text: str
    rider: str | None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("빈 질문")


@dataclass(frozen=True)
class Candidate:
    """후보(값 객체): 패시지 목록 안의 위치와 점수."""

    passage_idx: int
    score: float


@dataclass(frozen=True)
class RetrievalConfig:
    """검색 설정(값 객체).

    cand: 융합 뒤 재순위·중복 제거에 넘길 후보 수 / rrf_k: RRF 상수 /
    rider_mode: 질문이 특약을 가리킬 때 filter(그 특약만) · prefer(그 특약 먼저) · None /
    dedup_threshold: 이 비율 이상 겹치면 같은 패시지로 본다 / top_k: 제출 개수
    """

    cand: int = 30
    rrf_k: int = 60
    rider_mode: str | None = "filter"
    dedup_threshold: float | None = 0.7  # None이면 중복 제거를 하지 않는다
    dedup_mode: str = "symmetric"  # symmetric: 양방향 겹침 최댓값 / contained: 뒤 패시지가 앞에 담길 때만 뺀다
    widen_stage: str = "final"  # 넓히기(있다면) 시점 — final: 고른 뒤 / candidates: 재순위·중복 제거 전에 후보 전체
    top_k: int = TOP_K

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= TOP_K:
            raise ValueError(f"top_k={self.top_k}은 1~{TOP_K}")
        if self.cand < self.top_k:
            raise ValueError(f"cand={self.cand}는 top_k 이상이어야 한다")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k는 양수")
        if self.rider_mode not in RIDER_MODES:
            raise ValueError(f"rider_mode={self.rider_mode!r}는 {RIDER_MODES} 중 하나")
        if self.widen_stage not in WIDEN_STAGES:
            raise ValueError(f"widen_stage={self.widen_stage!r}는 {WIDEN_STAGES} 중 하나")
        if self.dedup_mode not in DEDUP_MODES:
            raise ValueError(f"dedup_mode={self.dedup_mode!r}는 {DEDUP_MODES} 중 하나")
        if self.dedup_threshold is not None and not 0.0 < self.dedup_threshold <= 1.0:
            raise ValueError("dedup_threshold는 0~1 또는 None")
