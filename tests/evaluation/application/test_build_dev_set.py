from policy_rag.evaluation.application.use_cases import BuildDevSet
from tests.evaluation.domain.test_dev_set_sampler import DOC


class FakeWriter:
    """블록 원문 앞 40자를 근거로 돌려준다. bad_pages 쪽이면 원문에 없는 근거를 낸다."""

    def __init__(self, bad_pages=(), none_pages=()):
        self.bad_pages, self.none_pages, self.calls = set(bad_pages), set(none_pages), []

    def write(self, source, style, mention_rider):
        self.calls.append((source.part.name, source.block.page, style, mention_rider))
        if source.block.page in self.none_pages:
            return None
        if source.block.page in self.bad_pages:
            return "질문?", "원문에 전혀 없는 지어낸 근거 문장입니다"
        rider = source.part.name if mention_rider else ""
        return f"{rider} 질문 {source.block.page}?".strip(), source.block.text[:40]


class InMemoryEvalSetRepository:
    def __init__(self):
        self.saved = {}

    def save(self, name, items):
        self.saved[name] = list(items)

    def load(self, name):
        return self.saved[name]


def test_build_dev_set_splits_disjoint_and_saves():
    repo = InMemoryEvalSetRepository()
    result = BuildDevSet(FakeWriter(), repo).run(DOC, n_dev=8, n_holdout=4, seed=3)
    assert (len(result.dev), len(result.holdout), result.discarded) == (8, 4, 0)
    dev_src = {(i.part_name_src, i.src_page) for i in result.dev}
    hold_src = {(i.part_name_src, i.src_page) for i in result.holdout}
    assert not dev_src & hold_src
    assert repo.saved["dev"] == result.dev and repo.saved["holdout"] == result.holdout
    assert [i.id for i in result.dev][:2] == ["d001", "d002"] and result.holdout[0].id == "h001"


def test_invalid_or_missing_evidence_is_discarded_and_counted():
    result = BuildDevSet(FakeWriter(bad_pages={1, 2}, none_pages={3}), InMemoryEvalSetRepository()).run(
        DOC, n_dev=8, n_holdout=4, seed=3)
    total = len(result.dev) + len(result.holdout)
    assert total + result.discarded == 12
    assert result.discarded >= 1
    assert all("지어낸" not in e.text for item in result.dev + result.holdout for e in item.evidences)


def test_named_rider_item_records_part_only_when_question_names_it():
    result = BuildDevSet(FakeWriter(), InMemoryEvalSetRepository()).run(DOC, n_dev=12, n_holdout=0, seed=3)
    rider_items = [i for i in result.dev if i.part_name_src == "표준하체인수특약"]
    assert any(i.part == "표준하체인수특약" for i in rider_items)
    assert all(i.part in (None, "표준하체인수특약") for i in rider_items)


def test_same_seed_same_result():
    a = BuildDevSet(FakeWriter(), InMemoryEvalSetRepository()).run(DOC, n_dev=6, n_holdout=3, seed=5)
    b = BuildDevSet(FakeWriter(), InMemoryEvalSetRepository()).run(DOC, n_dev=6, n_holdout=3, seed=5)
    assert a == b


def test_build_eval_set_avoids_existing_sources_and_names_ids():
    from policy_rag.evaluation.application.use_cases import BuildEvalSet
    repo = InMemoryEvalSetRepository()
    existing = BuildDevSet(FakeWriter(), repo).run(DOC, n_dev=8, n_holdout=4, seed=3)
    items, discarded = BuildEvalSet(FakeWriter(), repo).run(DOC, "holdout2", 10, seed=9,
                                                            exclude=existing.dev + existing.holdout)
    used = {(i.part_name_src, i.src_page) for i in existing.dev + existing.holdout}
    assert items and not used & {(i.part_name_src, i.src_page) for i in items}
    assert items[0].id == "holdout2-001" and repo.saved["holdout2"] == items and discarded == 0


def test_augment_eval_set_adds_equivalent_clauses_for_unnamed_items_only():
    from policy_rag.evaluation.application.use_cases import AugmentEvalSet
    from policy_rag.evaluation.domain.model import EvalItem, Evidence
    from policy_rag.policy.domain.model import Article, Block, BlockKind, Part, PartKind, PolicyDocument
    gold = "보험료의 납입을 연체하여 해지된 계약은 해지된 날부터 3년 이내에 부활을 청구할 수 있습니다."
    twin = gold.replace("계약은", "특약은")
    doc = PolicyDocument((
        Part("주계약", PartKind.MAIN, (Article("주계약", "", (Block("머리 " + gold, 1, BlockKind.TEXT),)),)),
        Part("보철특약", PartKind.RIDER, (Article("보철특약", "", (Block("머리 " + twin, 2, BlockKind.TEXT),)),)),
    ))
    repo = InMemoryEvalSetRepository()
    repo.save("dev", [EvalItem("d001", "질문", (Evidence(gold),), None, "일상 표현", 1, "주계약"),
                      EvalItem("d002", "보철특약 질문", (Evidence(twin),), "보철특약", "특약 지정", 2, "보철특약")])
    items, added = AugmentEvalSet(repo).run(doc, "dev", "dev_multi")
    assert added == 1 and repo.saved["dev_multi"] == items
    assert len(items[0].evidences) == 2 and "특약은" in items[0].evidences[1].text
    assert len(items[1].evidences) == 1


def test_build_eval_set_with_fixed_style_and_minimum_block_length():
    from policy_rag.evaluation.application.use_cases import BuildEvalSet
    writer = FakeWriter()
    items, _ = BuildEvalSet(writer, InMemoryEvalSetRepository()).run(
        DOC, "dev_long", 6, seed=4, style="복합 질문", min_block_chars=100)
    assert {style for _, _, style, _ in writer.calls} == {"복합 질문"}
    assert all(mention is False for _, _, _, mention in writer.calls)
    assert all(i.style == "복합 질문" for i in items)


class PlainFakeWriter(FakeWriter):
    """copy_pages 쪽이면 약관 원문을 그대로 베낀 질문을 낸다. two_part 요청을 기록한다."""

    def __init__(self, copy_pages=()):
        super().__init__()
        self.copy_pages, self.two_parts = set(copy_pages), []

    def write(self, source, style, mention_rider, two_part=False):
        self.two_parts.append(two_part)
        _, evidence = super().write(source, style, mention_rider)
        rider = source.part.name if mention_rider else ""
        question = f"{rider} 이럴 때는 어떻게 되는지 알려 주세요 {source.block.page}?".strip()
        if source.block.page in self.copy_pages:
            question = source.block.text[:40]
        return question, evidence


def test_plain_shape_asks_two_things_every_third_and_drops_copied_questions():
    from policy_rag.evaluation.application.use_cases import BuildEvalSet
    writer = PlainFakeWriter()
    items, discarded = BuildEvalSet(writer, InMemoryEvalSetRepository(), shape="plain").run(DOC, "plain", 9, seed=4)
    assert writer.two_parts == [False, False, True] * 3 and discarded == 0
    assert [i.style == "복합 질문" for i in items] == [False, False, True] * 3
    copied = PlainFakeWriter(copy_pages={1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
    items2, discarded2 = BuildEvalSet(copied, InMemoryEvalSetRepository(), shape="plain").run(DOC, "plain", 9, seed=4)
    assert discarded2 > 0 and len(items2) + discarded2 == 9
