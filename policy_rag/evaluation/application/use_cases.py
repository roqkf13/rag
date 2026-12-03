"""평가 컨텍스트의 유스케이스(인바운드 포트 구현)."""
import json
import re
from datetime import datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from policy_rag.evaluation.application.ports.inbound import DevSetBuild, RunStart
from policy_rag.evaluation.application.ports.outbound import (
    EvalSetRepository,
    LeaderboardLog,
    QuestionSource,
    QuestionWriter,
    RunArtifacts,
    RunHistory,
    RunLog,
)
from policy_rag.evaluation.domain.model import EvalItem, Evidence, Metrics, RunRecord, SourceBlock, Submission
from policy_rag.evaluation.domain.services import (
    MIN_SOURCE_BLOCK_CHARS,
    PLAIN_MAX_LITERAL,
    TWO_PART_STYLE,
    DevSetSampler,
    EquivalentClauseFinder,
    LiteralnessMeter,
    MetricsCalculator,
    assign_plain_styles,
    assign_style,
    part_bodies,
)
from policy_rag.policy.domain.model import Passage, PolicyDocument
from policy_rag.shared.domain.fingerprint import fingerprint
from policy_rag.shared.domain.text import normalize

MIN_EVIDENCE_CHARS = 10  # 정규화 뒤 근거 최소 글자 수
RIDER_SUFFIX = re.compile(r"\(.*\)$")
SUBMISSION_FILE = "submission.json"
FIXED_SPLITS = ("dev", "holdout")  # runs.csv에 고정 열이 있는 평가셋


class BuildDevSet:
    """블록을 표집해 질문·근거를 만들고, 근거가 원문에 그대로 있는 문항만 개발셋·홀드아웃으로 저장한다."""

    def __init__(self, writer: QuestionWriter, repository: EvalSetRepository,
                 sampler: DevSetSampler | None = None) -> None:
        self._writer = writer
        self._repository = repository
        self._sampler = sampler or DevSetSampler()

    def run(self, document: PolicyDocument, n_dev: int, n_holdout: int, seed: int) -> DevSetBuild:
        sources = self._sampler.sample(document, n_dev + n_holdout, seed)
        dev, dev_discarded = self._generate(sources[:n_dev], "d")
        holdout, holdout_discarded = self._generate(sources[n_dev:], "h")
        self._repository.save("dev", dev)
        self._repository.save("holdout", holdout)
        return DevSetBuild(dev, holdout, dev_discarded + holdout_discarded)

    def _generate(self, sources: Sequence[SourceBlock], prefix: str) -> tuple[list[EvalItem], int]:
        return _generate_items(self._writer, sources, lambda n: f"{prefix}{n:03d}")


class BuildEvalSet:
    """이름을 붙인 평가셋 하나를 더 만든다. 기존 평가셋이 쓴 (부, 쪽)은 표집하지 않는다(새 홀드아웃용)."""

    def __init__(self, writer: QuestionWriter, repository: EvalSetRepository,
                 sampler: DevSetSampler | None = None, shape: str = "default") -> None:
        """shape: default(유형 순번 배정) | plain(실제 대회 질문 모양 — 두 가지 묻기 1/3, 약관 문구 많이 쓴 질문 버림)."""
        if shape not in ("default", "plain"):
            raise ValueError(f"shape={shape!r}는 default 또는 plain")
        self._writer = writer
        self._repository = repository
        self._sampler = sampler or DevSetSampler()
        self._shape = shape

    def run(self, document: PolicyDocument, name: str, n: int, seed: int,
            exclude: Sequence[EvalItem] = (), style: str | None = None,
            min_block_chars: int = MIN_SOURCE_BLOCK_CHARS, exclude_by: str = "page") -> tuple[list[EvalItem], int]:
        """style을 주면 모든 문항을 그 유형으로(특약명 언급 없이) 만든다.
        exclude_by: page면 기존 셋이 쓴 (부, 쪽)을, evidence면 기존 근거가 들어 있는 블록만 뺀다."""
        if exclude_by == "evidence":
            texts = [e.text for item in exclude for e in item.evidences]
            sources = self._sampler.sample(document, n, seed, min_block_chars=min_block_chars, exclude_evidence=texts)
        else:
            used = {(item.part_name_src, item.src_page) for item in exclude}
            sources = self._sampler.sample(document, n, seed, exclude=used, min_block_chars=min_block_chars)
        make_id = lambda number: f"{name}-{number:03d}"  # noqa: E731
        if self._shape == "plain":
            items, discarded = _generate_plain_items(self._writer, sources, make_id, LiteralnessMeter(document))
        else:
            items, discarded = _generate_items(self._writer, sources, make_id, style)
        self._repository.save(name, items)
        return items, discarded


def _generate_items(writer: QuestionWriter, sources: Sequence[SourceBlock],
                    make_id: Callable[[int], str], style_override: str | None = None) -> tuple[list[EvalItem], int]:
    items: list[EvalItem] = []
    discarded = 0
    for index, source in enumerate(sources):
        style, mention_rider = (style_override, False) if style_override else assign_style(source, index)
        reply = writer.write(source, style, mention_rider)
        if reply is None or not _evidence_in_source(reply[1], source):
            discarded += 1
            continue
        question, evidence = reply
        named = source.part.name if mention_rider and _names_part(question, source.part.name) else None
        items.append(EvalItem(id=make_id(len(items) + 1), question=question, evidences=(Evidence(evidence),),
                              part=named, style=style, src_page=source.block.page,
                              part_name_src=source.part.name))
    return items, discarded


def _generate_plain_items(writer: QuestionWriter, sources: Sequence[SourceBlock], make_id: Callable[[int], str],
                          meter: LiteralnessMeter) -> tuple[list[EvalItem], int]:
    items: list[EvalItem] = []
    discarded = 0
    for source, (style, mention_rider, two_part) in zip(sources, assign_plain_styles(sources)):
        reply = writer.write(source, style, mention_rider, two_part=two_part)
        if reply is None or not _evidence_in_source(reply[1], source):
            discarded += 1
            continue
        question, evidence = reply
        names = (source.part.name, source.part.name.split("(")[0])
        if meter.ratio(question, ignore=names) > PLAIN_MAX_LITERAL:
            discarded += 1
            continue
        named = source.part.name if mention_rider and _names_part(question, source.part.name) else None
        items.append(EvalItem(id=make_id(len(items) + 1), question=question, evidences=(Evidence(evidence),),
                              part=named, style=TWO_PART_STYLE if two_part else style, src_page=source.block.page,
                              part_name_src=source.part.name))
    return items, discarded


def _evidence_in_source(evidence: str, source: SourceBlock) -> bool:
    normalized = normalize(evidence)
    return len(normalized) >= MIN_EVIDENCE_CHARS and normalized in normalize(source.block.text)


def _names_part(question: str, part_name: str) -> bool:
    return normalize(RIDER_SUFFIX.sub("", part_name)) in normalize(question)


class EvaluateRun:
    """나눔(dev·holdout)마다 지표를 계산하고 문항별 예측을 남긴 뒤, 실행 기록을 맨 마지막에 덧붙인다.

    지표는 두 가지다. 기본은 대회 채점처럼 텍스트만 보고, 엄격(strict)은 특약을 지정한 문항에서
    그 특약이 아닌 부의 패시지를 오답으로 친다(대회 규칙 「특약을 지정한 질문은 그 특약 조항만 정답」).
    """

    def __init__(self, run_log: RunLog, artifacts: RunArtifacts, calculator: MetricsCalculator | None = None) -> None:
        self._run_log = run_log
        self._artifacts = artifacts
        self._calculator = calculator or MetricsCalculator()

    def run(self, record: RunRecord, items_by_split: Mapping[str, Sequence[EvalItem]],
            predictions_by_split: Mapping[str, Mapping[str, Sequence[Passage]]]) -> dict[str, Metrics]:
        metrics: dict[str, Metrics] = {}
        strict: dict[str, Metrics] = {}
        for split, items in items_by_split.items():
            predictions = predictions_by_split.get(split, {})
            texts = {qid: [p.text for p in passages] for qid, passages in predictions.items()}
            metrics[split], first_hit = self._calculator.calculate(texts, items)
            strict[split], first_hit_strict = self._calculator.calculate(_strict_texts(items, predictions), items)
            self._artifacts.save_text(record.run_id, f"{split}_preds.jsonl",
                                      _prediction_lines(items, predictions, first_hit, first_hit_strict))
        extra = {split: value for split, value in metrics.items() if split not in FIXED_SPLITS}
        self._run_log.append(replace(record, dev=metrics.get("dev"), holdout=metrics.get("holdout"),
                                     dev_strict=strict.get("dev"), holdout_strict=strict.get("holdout"),
                                     extra=extra))
        return metrics


def _strict_texts(items: Sequence[EvalItem], predictions: Mapping[str, Sequence[Passage]]) -> dict[str, list[str]]:
    """특약을 지정한 문항은 다른 부의 패시지를 빈 문자열(오답)로 바꾼다. 순위는 그대로 둔다."""
    strict: dict[str, list[str]] = {}
    for item in items:
        passages = predictions.get(item.id, [])
        strict[item.id] = [p.text if item.part is None or p.part_name == item.part else "" for p in passages]
    return strict


def _prediction_lines(items: Sequence[EvalItem], predictions: Mapping[str, Sequence[Passage]],
                      first_hit: Mapping[str, int | None], first_hit_strict: Mapping[str, int | None]) -> str:
    return "".join(
        json.dumps({"id": item.id, "question": item.question, "style": item.style, "part": item.part,
                    "part_name_src": item.part_name_src, "gold": [e.text for e in item.evidences],
                    "first_hit": first_hit[item.id], "first_hit_strict": first_hit_strict[item.id],
                    "contexts": [p.text for p in predictions.get(item.id, [])],
                    "context_parts": [p.part_name for p in predictions.get(item.id, [])]},
                   ensure_ascii=False) + "\n"
        for item in items
    )


class ExportSubmission:
    """대회 규칙을 통과한 제출만 파일로 쓴다(어기면 아무것도 쓰지 않고 예외)."""

    def __init__(self, artifacts: RunArtifacts) -> None:
        self._artifacts = artifacts

    def run(self, run_id: str, questions: Mapping[str, str], contexts: Mapping[str, Sequence[str]]) -> str:
        submission = Submission.create(contexts, list(questions))
        return self._artifacts.save_text(run_id, SUBMISSION_FILE, submission.to_json(questions))


LEADERBOARD_N = 250  # 대회 질문 수


class RecordLeaderboard:
    """사이트에서 확인한 리더보드 점수를 실행 기록의 run_id와 묶어 덧붙인다(없는 run_id·범위 밖 값은 거부)."""

    def __init__(self, history: RunHistory, leaderboard: LeaderboardLog, clock: Callable[[], str]) -> None:
        self._history = history
        self._leaderboard = leaderboard
        self._clock = clock

    def run(self, run_id: str, mrr5: float, hit1: float, hit5: float) -> None:
        if run_id not in {row["run_id"] for row in self._history.rows()}:
            raise ValueError(f"runs.csv에 없는 run_id: {run_id}")
        self._leaderboard.append(run_id, Metrics(mrr5=mrr5, hit1=hit1, hit5=hit5, n=LEADERBOARD_N), self._clock())


class ReadRunTable:
    """실행 기록에 리더보드 점수(가장 최근 제출)를 붙인 표."""

    def __init__(self, history: RunHistory, leaderboard: LeaderboardLog) -> None:
        self._history = history
        self._leaderboard = leaderboard

    def run(self) -> list[dict[str, str]]:
        latest = {row["run_id"]: row for row in self._leaderboard.rows()}
        empty = {"lb_mrr5": "", "lb_hit1": "", "lb_hit5": ""}
        return [{**row, **{key: latest.get(row["run_id"], empty)[key] for key in empty}}
                for row in self._history.rows()]


CONFIG_FILE = "config.json"


class StartRun:
    """실행 기록의 머리(run_id·지문)를 만들고 설정·입력 지문을 실행 폴더에 남긴다.

    run_id = 시각 + 프리셋 + 지문(설정·바깥 입력·패시지·평가 문항) 앞자리 — 결과를 바꾸는 입력이 하나라도 다르면 달라진다.
    """

    def __init__(self, artifacts: RunArtifacts, clock: Callable[[], datetime]) -> None:
        self._artifacts = artifacts
        self._clock = clock

    def run(self, start: RunStart) -> RunRecord:
        config_json = json.dumps({"config": start.config, "inputs": start.inputs}, ensure_ascii=False, sort_keys=True)
        passages_sha = fingerprint(f"{p.part_name}\x00{p.article_title}\x00{p.text}" for p in start.passages)
        devset_sha = fingerprint(
            part
            for split in sorted(start.items_by_split)
            for item in start.items_by_split[split]
            for part in (split, item.id, item.question, *(e.text for e in item.evidences), item.part or "")
        )
        created = self._clock()
        run_id = f"{created:%m%d-%H%M%S}-{start.preset}-{fingerprint([config_json, passages_sha, devset_sha])[:6]}"
        self._artifacts.save_text(run_id, CONFIG_FILE, json.dumps(
            {"preset": start.preset, "config": start.config, "inputs": start.inputs,
             "passages_sha": passages_sha, "devset_sha": devset_sha}, ensure_ascii=False, indent=1))
        return RunRecord(run_id=run_id, created_at=created.isoformat(timespec="seconds"), change=start.change,
                         preset=start.preset, config=config_json, passages_sha=passages_sha, devset_sha=devset_sha,
                         n_passages=len(start.passages), seconds=start.seconds,
                         llm_calls=start.llm_calls, llm_failures=start.llm_failures)


class LoadEvalSet:
    def __init__(self, repository: EvalSetRepository) -> None:
        self._repository = repository

    def run(self, split: str) -> list[EvalItem]:
        return self._repository.load(split)


class LoadContestQuestions:
    def __init__(self, source: QuestionSource) -> None:
        self._source = source

    def run(self) -> dict[str, str]:
        return self._source.load()


class AugmentEvalSet:
    """특약 이름이 없는 문항에 「다른 부의 같은 조항」을 근거로 더한 새 평가셋을 만든다(원래 셋은 고치지 않는다)."""

    def __init__(self, repository: EvalSetRepository, finder: EquivalentClauseFinder | None = None) -> None:
        self._repository = repository
        self._finder = finder or EquivalentClauseFinder()

    def run(self, document: PolicyDocument, source: str, target: str) -> tuple[list[EvalItem], int]:
        bodies = part_bodies(document)
        augmented: list[EvalItem] = []
        added = 0
        for item in self._repository.load(source):
            extra = self._equivalents(item, bodies) if item.part is None else ()
            if extra:
                added += 1
                item = replace(item, evidences=item.evidences + extra)
            augmented.append(item)
        self._repository.save(target, augmented)
        return augmented, added

    def _equivalents(self, item: EvalItem, bodies: Mapping[str, str]) -> tuple[Evidence, ...]:
        found = []
        for evidence in item.evidences:
            for text in self._finder.find(evidence.text, bodies, exclude_part=item.part_name_src).values():
                if normalize(text) and normalize(text) != normalize(evidence.text):
                    found.append(Evidence(text))
        return tuple(found)
