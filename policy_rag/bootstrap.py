"""조립 루트(Composition Root): 어댑터를 만들어 유스케이스에 주입하고 인바운드 포트를 돌려준다.

어댑터를 import하는 곳은 이 파일뿐이다(tests/architecture가 강제). 무거운 어댑터(모델·LLM)는 필요할 때 만든다.
실험 설정은 `presets.py`에 둔다 — 실험은 프리셋을 하나 더하고 `run.py eval --preset <이름> --change "..."`로 잰다.
"""
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from policy_rag.evaluation.adapters.csv_leaderboard_log import CsvLeaderboardLog
from policy_rag.evaluation.adapters.csv_run_log import CsvRunLog
from policy_rag.evaluation.adapters.file_run_artifacts import FileRunArtifacts
from policy_rag.evaluation.adapters.haiku_question_writer import HaikuQuestionWriter
from policy_rag.evaluation.adapters.jsonl_eval_set_repository import JsonlEvalSetRepository
from policy_rag.evaluation.adapters.template_question_source import TemplateQuestionSource
from policy_rag.evaluation.application.ports.inbound import (
    AugmentEvalSetPort,
    BuildDevSetPort,
    BuildEvalSetPort,
    EvaluateRunPort,
    ExportSubmissionPort,
    LoadContestQuestionsPort,
    LoadEvalSetPort,
    ReadRunTablePort,
    RecordLeaderboardPort,
    StartRunPort,
)
from policy_rag.evaluation.application.use_cases import (
    AugmentEvalSet,
    BuildDevSet,
    BuildEvalSet,
    EvaluateRun,
    ExportSubmission,
    LoadContestQuestions,
    LoadEvalSet,
    ReadRunTable,
    RecordLeaderboard,
    StartRun,
)
from policy_rag.policy.adapters.jsonl_policy_repository import JsonlPolicyRepository
from policy_rag.policy.adapters.pymupdf_reader import PyMuPdfReader
from policy_rag.policy.application.ports.inbound import InterpretPolicyPort, SegmentPassagesPort
from policy_rag.policy.application.use_cases import ExpandPassages, InterpretPolicy, SegmentPassages
from policy_rag.policy.domain.model import MAIN_PART_NAME, Passage, SegmentationPolicy
from policy_rag.policy.domain.services import HEADING_MAX_X0, StructureInterpreter
from policy_rag.retrieval.adapters.bm25_kiwi import KiwiBm25Index
from policy_rag.retrieval.adapters.cross_encoder import CrossEncoderReranker
from policy_rag.retrieval.adapters.dense_st import SentenceTransformerIndex
from policy_rag.retrieval.adapters.haiku_query_rewriter import HaikuQueryRewriter
from policy_rag.retrieval.adapters.haiku_reranker import HaikuReranker
from policy_rag.retrieval.application.ports.inbound import RetrievePassagesPort
from policy_rag.retrieval.application.two_stage import TwoStageReranker
from policy_rag.retrieval.application.use_cases import RetrievePassages
from policy_rag.retrieval.domain.model import RetrievalConfig
from policy_rag.retrieval.domain.services import RiderResolver
from policy_rag.presets import MODEL_REVISIONS, PRESETS
from policy_rag.shared.adapters.llm_cache import DEFAULT_EFFORT, MODEL, CachedHaiku, estimated_cost_usd
from policy_rag.shared.adapters.runtime import device_description, file_sha, tree_sha
from policy_rag.shared.adapters.settings import load_api_key
from policy_rag.shared.domain.contest_rules import MAX_PASSAGE_CHARS

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PreparedRun:
    """프리셋 하나를 조립한 결과: 검색 포트와, 실행 기록에 넘길 패시지·설정·입력 지문."""

    preset: str
    config: dict
    inputs: dict[str, str]
    passages: list[Passage]
    retriever: RetrievePassagesPort
    uses_external_llm: bool  # 질문을 외부 LLM(Anthropic API)으로 보내는가


def uses_external_llm(config: dict) -> bool:
    """이 프리셋이 질문을 외부 LLM(Anthropic API)으로 보내는가 — 재순위든 질의 재작성이든."""
    return bool((config["reranker"] and config["llm_rerank_top"]) or config["query_rewrite"])


def run_inputs(root: Path, config: dict) -> dict[str, str]:
    """결과를 바꾸는 바깥 입력의 지문: 코드·PDF·대회 질문 파일·장치·정밀도·설정 전체(기본값 포함)·LLM."""
    inputs = {
        "code_sha": tree_sha(Path(root) / "policy_rag"),
        "pdf_sha": file_sha(Path(root) / "data" / "raw" / "policy.pdf"),
        "template_sha": file_sha(Path(root) / "data" / "raw" / "submission_template.json"),
        "device": device_description(),
        "segmentation": json.dumps(asdict(SegmentationPolicy(**config["segmentation"])), sort_keys=True),
        "retrieval": json.dumps(asdict(RetrievalConfig(**config["retrieval"])), sort_keys=True),
    }
    models = {config[key]: MODEL_REVISIONS.get(config[key]) for key in ("dense", "reranker") if config[key]}
    inputs["models"] = json.dumps(models, sort_keys=True)
    if uses_external_llm(config):
        inputs["llm"] = (f"{MODEL} effort={config['llm_effort']} passes={config['llm_passes']} "
                         f"prompt={config['llm_prompt']} rewrite={config['query_rewrite']} "
                         f"keep={config['llm_keep_margin']} view={config['llm_view']}")
        if config["llm_group_first"]:
            inputs["llm"] += f" group={config['llm_group_first']}"
        if config["llm_max_tokens"]:
            inputs["llm"] += f" max_tokens={config['llm_max_tokens']}"
    return inputs


class App:
    """인바운드 포트 묶음."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = Path(root)
        self.pdf_path = str(self.root / "data" / "raw" / "policy.pdf")
        self._policy_repository = JsonlPolicyRepository(self.root / "artifacts" / "policy.jsonl")
        self._eval_sets = JsonlEvalSetRepository(self.root / "data" / "dev")
        self._artifacts = FileRunArtifacts(self.root / "runs")
        self._run_log = CsvRunLog(self.root / "runs.csv")
        self._leaderboard = CsvLeaderboardLog(self.root / "leaderboard.csv")
        self._llms: dict[str, CachedHaiku] = {}

    # 약관
    def interpret_policy(self, table_mode: str = "lines",
                         numbered_heading_max_x0: float = HEADING_MAX_X0) -> InterpretPolicyPort:
        return InterpretPolicy(PyMuPdfReader(table_mode), self._policy_repository,
                               StructureInterpreter(numbered_heading_max_x0=numbered_heading_max_x0))

    def segment_passages(self) -> SegmentPassagesPort:
        return SegmentPassages(self._policy_repository)

    # 검색 — 매번 PDF를 다시 해석해 저장본이 코드와 어긋나지 않게 한다
    def prepare(self, preset: str) -> PreparedRun:
        config = PRESETS[preset]
        document = self.interpret_policy(config["table_mode"], config["numbered_heading_max_x0"]).run(self.pdf_path)
        passages = self.segment_passages().run(SegmentationPolicy(**config["segmentation"]))
        texts = [getattr(p, config["index_field"]) for p in passages]
        lexical = KiwiBm25Index(texts) if config["lexical"] else None
        dense = (SentenceTransformerIndex(texts, config["dense"], self.root / "artifacts" / "emb",
                                          revision=MODEL_REVISIONS.get(config["dense"]))
                 if config["dense"] else None)
        reranker = (CrossEncoderReranker(config["reranker"], revision=MODEL_REVISIONS.get(config["reranker"]))
                    if config["reranker"] else None)
        if reranker is not None and config["llm_rerank_top"]:
            cap = {"max_tokens": config["llm_max_tokens"]} if config["llm_max_tokens"] else {}
            haiku = HaikuReranker(self._haiku(config["llm_effort"]), passes=config["llm_passes"],
                                  prompt=config["llm_prompt"], **cap)
            reranker = TwoStageReranker(reranker, haiku, config["llm_rerank_top"],
                                        keep_first_margin=config["llm_keep_margin"],
                                        second_view=self._widened_view(passages, config),
                                        group_of=self._group_of(passages, config))
        resolver = RiderResolver([part.name for part in document.riders()],
                                 MAIN_PART_NAME if config["route_main"] else None)
        widener = (ExpandPassages(self._policy_repository, config["expand_to"], config["expand_before_ratio"])
                   if config["expand_to"] else None)
        rewriter = HaikuQueryRewriter(self._haiku(config["llm_effort"])) if config["query_rewrite"] else None
        retriever = RetrievePassages(passages, lexical, dense, reranker, resolver,
                                     RetrievalConfig(**config["retrieval"]), widener=widener, rewriter=rewriter)
        return PreparedRun(preset=preset, config=config, inputs=run_inputs(self.root, config), passages=passages,
                           retriever=retriever, uses_external_llm=uses_external_llm(config))

    def _group_of(self, passages: list[Passage], config: dict):
        """같은 조항 규칙을 켰을 때: 색인 글 → (부, 조 제목) 대응표."""
        if config["llm_group_first"] is None:
            return None
        if config["llm_group_first"] != "article":
            raise ValueError(f"llm_group_first={config['llm_group_first']!r}는 article 또는 None")
        return {p.index_text: (p.part_name, p.article_title) for p in passages}.get

    def _widened_view(self, passages: list[Passage], config: dict):
        """Haiku에 넓힌 글을 보여 줄 때: 원래 색인 글 → 넓힌 색인 글 대응표(넓히기는 질문과 무관하게 정해진다)."""
        if config["llm_view"] != "widened":
            return None
        widened = ExpandPassages(self._policy_repository, MAX_PASSAGE_CHARS, config["expand_before_ratio"]).run(passages)
        return {p.index_text: w.index_text for p, w in zip(passages, widened)}.get

    # 평가
    def build_dev_set(self, dev_dir: str | None = None) -> BuildDevSetPort:
        repository = JsonlEvalSetRepository(Path(dev_dir)) if dev_dir else self._eval_sets
        return BuildDevSet(HaikuQuestionWriter(self._haiku()), repository)

    def build_eval_set(self, evidence: str = "short") -> BuildEvalSetPort:
        shape = "plain" if evidence == "plain" else "default"
        return BuildEvalSet(HaikuQuestionWriter(self._haiku(), evidence=evidence), self._eval_sets, shape=shape)

    def augment_eval_set(self) -> AugmentEvalSetPort:
        return AugmentEvalSet(self._eval_sets)

    def load_eval_set(self) -> LoadEvalSetPort:
        return LoadEvalSet(self._eval_sets)

    def load_contest_questions(self) -> LoadContestQuestionsPort:
        return LoadContestQuestions(TemplateQuestionSource(self.root / "data" / "raw" / "submission_template.json"))

    def start_run(self) -> StartRunPort:
        return StartRun(self._artifacts, clock=datetime.now)

    def evaluate_run(self) -> EvaluateRunPort:
        return EvaluateRun(self._run_log, self._artifacts)

    def export_submission(self) -> ExportSubmissionPort:
        return ExportSubmission(self._artifacts)

    def record_leaderboard(self) -> RecordLeaderboardPort:
        return RecordLeaderboard(self._run_log, self._leaderboard,
                                 clock=lambda: datetime.now().isoformat(timespec="seconds"))

    def run_table(self) -> ReadRunTablePort:
        return ReadRunTable(self._run_log, self._leaderboard)

    # 진단: LLM 사용량(실행 기록에 넣고, 실패가 있으면 CLI가 제출을 막는다)
    def llm_usage(self) -> dict[str, int]:
        stats = self._llm_stats()
        return {"api_calls": stats["api_calls"], "failures": stats["failures"]}

    def llm_report(self) -> str:
        if not self._llms:
            return "LLM 호출 없음"
        stats = self._llm_stats()
        errors = [llm.last_error for llm in self._llms.values() if llm.last_error]
        report = (f"LLM 호출 {stats['api_calls']}회 · 캐시 적중 {stats['cache_hits']}회 · 실패 {stats['failures']}회 · "
                  f"토큰 입력 {stats['input_tokens']:,} / 출력 {stats['output_tokens']:,} · "
                  f"추정 비용 ${estimated_cost_usd(stats):.4f}")
        return report + (f" · 마지막 오류: {errors[-1]}" if errors else "")

    def _llm_stats(self) -> dict[str, int]:
        keys = ("api_calls", "cache_hits", "failures", "input_tokens", "output_tokens",
                "cache_read_tokens", "cache_write_tokens")
        return {key: sum(llm.stats[key] for llm in self._llms.values()) for key in keys}

    def _haiku(self, effort: str = DEFAULT_EFFORT) -> CachedHaiku:
        if effort not in self._llms:
            api_key = load_api_key(self.root / ".env")
            if not api_key:
                raise RuntimeError("CLAUDE_API_KEY가 환경변수나 .env에 없다")
            self._llms[effort] = CachedHaiku(self.root / "artifacts" / "llm_cache", api_key=api_key, effort=effort)
        return self._llms[effort]


def build() -> App:
    return App()
