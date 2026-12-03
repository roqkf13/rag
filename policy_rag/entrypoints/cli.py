"""드라이빙 어댑터: 명령줄 → 인바운드 포트. 유스케이스 구현·어댑터를 직접 모른다."""
import argparse
import sys
import time
from collections.abc import Callable, Sequence

from policy_rag.bootstrap import build
from policy_rag.evaluation.application.ports.inbound import RunStart


def main(argv: Sequence[str] | None = None, app_factory: Callable = build) -> int:
    args = _parser().parse_args(argv)
    app = app_factory()
    if args.command == "devset":
        return _devset(app, args)
    if args.command == "evalset":
        return _evalset(app, args)
    if args.command == "augment":
        return _augment(app, args)
    if args.command == "eval":
        return _eval(app, args)
    if args.command == "lb":
        app.record_leaderboard().run(args.run_id, args.mrr5, args.hit1, args.hit5)
        print(f"리더보드 점수 기록: {args.run_id}")
        return 0
    if args.command == "report":
        print(format_run_table(app.run_table().run()))
        return 0
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run.py", description="보험 약관 RAG 검색 대회")
    commands = parser.add_subparsers(dest="command", required=True)
    devset = commands.add_parser("devset", help="Haiku로 개발셋·홀드아웃을 만든다")
    devset.add_argument("--n-dev", type=int, default=200)
    devset.add_argument("--n-holdout", type=int, default=100)
    devset.add_argument("--seed", type=int, default=42)
    devset.add_argument("--out", default=None, help="저장 폴더(기본 data/dev)")
    evalset = commands.add_parser("evalset", help="기존 평가셋과 쪽이 겹치지 않는 평가셋을 하나 더 만든다(새 홀드아웃)")
    evalset.add_argument("--name", required=True)
    evalset.add_argument("--n", type=int, required=True)
    evalset.add_argument("--seed", type=int, required=True)
    evalset.add_argument("--exclude", default="dev,holdout", help="쉼표로 구분한 기존 평가셋 이름")
    evalset.add_argument("--exclude-by", choices=("page", "evidence"), default="page",
                         help="page: 기존 셋이 쓴 쪽을 통째로 뺀다 / evidence: 기존 근거가 든 블록만 뺀다")
    evalset.add_argument("--min-block", type=int, default=None,
                         help="표집할 블록의 최소 글자 수(기본: 짧은 모드 80, --long 300, --plain 150)")
    evalset.add_argument("--table-mode", choices=("lines", "cells"), default="lines",
                         help="약관 표 읽기: lines 줄 높이로 행 추정 / cells PyMuPDF 표 인식(D와 같음)")
    evalset.add_argument("--plain", action="store_true",
                         help="실제 대회 질문 모양(일상어, 약관 문구 적게, 두 가지 묻기 1/3, 특약 블록 5개 중 3개에 이름)")
    evalset.add_argument("--long", action="store_true",
                         help="두 가지를 함께 묻는 질문 + 연속된 2~3문장(120~400자) 근거로 만든다(300자 이상 블록에서)")
    augment = commands.add_parser("augment", help="특약 이름 없는 문항에 다른 부의 같은 조항을 근거로 더한 <셋>_multi를 만든다")
    augment.add_argument("--sets", default="dev,holdout,holdout2", help="쉼표로 구분한 원래 평가셋 이름")
    evaluate = commands.add_parser("eval", help="프리셋으로 검색해 개발셋을 재고 runs.csv에 기록한다")
    evaluate.add_argument("--preset", required=True, help="presets.PRESETS의 이름")
    evaluate.add_argument("--change", required=True, help="이번 실행에서 바꾼 것(필수)")
    evaluate.add_argument("--splits", default="dev", help="쉼표로 구분: dev,holdout")
    evaluate.add_argument("--submit", action="store_true", help="대회 질문 250개로 submission.json도 만든다")
    evaluate.add_argument("--allow-external-llm", action="store_true",
                          help="LLM 프리셋으로 --submit 할 때 대회 질문을 Anthropic API로 보내는 것을 허락한다")
    leaderboard = commands.add_parser("lb", help="사이트에서 확인한 리더보드 점수를 run_id에 붙여 기록한다")
    leaderboard.add_argument("--run-id", required=True)
    leaderboard.add_argument("--mrr5", type=float, required=True)
    leaderboard.add_argument("--hit1", type=float, required=True)
    leaderboard.add_argument("--hit5", type=float, required=True)
    commands.add_parser("report", help="Run 기록 표(마크다운)를 출력한다")
    return parser


def _devset(app, args: argparse.Namespace) -> int:
    document = app.interpret_policy().run(app.pdf_path)
    result = app.build_dev_set(args.out).run(document, args.n_dev, args.n_holdout, args.seed)
    print(f"dev {len(result.dev)} · holdout {len(result.holdout)} · 버림 {result.discarded}")
    print(app.llm_report())
    return 0


LONG_STYLE = "복합 질문"
LONG_MIN_BLOCK_CHARS = 300
PLAIN_MIN_BLOCK_CHARS = 150  # 실제 질문 모양 모드(1단계 plain_pilot과 같음)


def _evalset(app, args: argparse.Namespace) -> int:
    if args.long and args.plain:
        print("--long과 --plain은 함께 쓸 수 없다")
        return 2
    document = app.interpret_policy(args.table_mode).run(app.pdf_path)
    exclude = [item for name in args.exclude.split(",") if name.strip()
               for item in app.load_eval_set().run(name.strip())]
    if args.plain:
        items, discarded = app.build_eval_set(evidence="plain").run(
            document, args.name, args.n, args.seed, exclude=exclude,
            min_block_chars=args.min_block or PLAIN_MIN_BLOCK_CHARS, exclude_by=args.exclude_by)
    elif args.long:
        items, discarded = app.build_eval_set(evidence="long").run(
            document, args.name, args.n, args.seed, exclude=exclude, style=LONG_STYLE,
            min_block_chars=args.min_block or LONG_MIN_BLOCK_CHARS, exclude_by=args.exclude_by)
    else:
        items, discarded = app.build_eval_set().run(document, args.name, args.n, args.seed, exclude=exclude,
                                                    min_block_chars=args.min_block or 80, exclude_by=args.exclude_by)
    print(f"{args.name} {len(items)} · 버림 {discarded}")
    print(app.llm_report())
    return 0


def _augment(app, args: argparse.Namespace) -> int:
    document = app.interpret_policy().run(app.pdf_path)
    for source in [name.strip() for name in args.sets.split(",") if name.strip()]:
        target = f"{source}_multi"
        _, added = app.augment_eval_set().run(document, source, target)
        print(f"{source} → {target}: 근거를 더한 문항 {added}")
    return 0


EXTERNAL_LLM_REFUSAL = (
    "이 프리셋은 대회 질문을 외부 LLM(Anthropic API)으로 보낸다. 대회 규칙(평가셋 외부 공유 금지)을 확인한 뒤 "
    "--allow-external-llm 을 붙여 다시 실행한다. 아무것도 보내지 않았다."
)


def _eval(app, args: argparse.Namespace) -> int:
    started = time.perf_counter()
    prepared = app.prepare(args.preset)
    if args.submit and prepared.uses_external_llm and not args.allow_external_llm:
        print(EXTERNAL_LLM_REFUSAL, file=sys.stderr)
        return 2
    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    items = {split: app.load_eval_set().run(split) for split in splits}
    predictions = {split: {item.id: prepared.retriever.run(item.question) for item in items[split]}
                   for split in splits}
    questions = app.load_contest_questions().run() if args.submit else {}
    contexts = {qid: [p.text for p in prepared.retriever.run(question)] for qid, question in questions.items()}
    usage = app.llm_usage()
    record = app.start_run().run(RunStart(
        preset=prepared.preset, config=prepared.config, inputs=prepared.inputs, passages=prepared.passages,
        items_by_split=items, change=args.change, seconds=time.perf_counter() - started,
        llm_calls=usage["api_calls"], llm_failures=usage["failures"]))
    metrics = app.evaluate_run().run(record, items, predictions)
    for split, value in metrics.items():
        print(f"{split} MRR@5 {value.mrr5:.4f} · Hit@1 {value.hit1:.4f} · Hit@5 {value.hit5:.4f} · n={value.n}")
    if prepared.uses_external_llm:
        print(app.llm_report())
    print(f"run_id {record.run_id} · {record.seconds:.0f}초")
    if args.submit:
        if usage["failures"]:
            print(f"LLM 실패 {usage['failures']}건 — 실패한 질문은 교차 인코더 순서로 대체됐으므로 제출 파일을 만들지 않는다.")
            return 1
        print("제출 파일:", app.export_submission().run(record.run_id, questions, contexts))
    return 0


REPORT_COLUMNS = ("run_id", "preset", "change", "dev_mrr5", "holdout_mrr5", "lb_mrr5")


def format_run_table(rows: Sequence[dict[str, str]]) -> str:
    lines = ["| " + " | ".join(REPORT_COLUMNS) + " |", "|" + "---|" * len(REPORT_COLUMNS)]
    lines += ["| " + " | ".join(row.get(column, "").replace("|", "/") for column in REPORT_COLUMNS) + " |"
              for row in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
