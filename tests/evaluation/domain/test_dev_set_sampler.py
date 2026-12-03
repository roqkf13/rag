from policy_rag.evaluation.domain.model import QUESTION_STYLES, SourceBlock
from policy_rag.evaluation.domain.services import DevSetSampler, assign_style
from policy_rag.policy.domain.model import Article, Block, BlockKind, Part, PartKind, PolicyDocument

LONG = "보험금 지급 사유와 지급 제한에 관한 충분히 긴 본문 문장입니다. " * 3


def _part(name: str, kind: PartKind, n_blocks: int, kind_of_block=BlockKind.TEXT) -> Part:
    blocks = tuple(Block(f"{name} {i}번 {LONG}", i + 1, kind_of_block) for i in range(n_blocks))
    return Part(name, kind, (Article(name, "제1조 목적", blocks),))


DOC = PolicyDocument((
    _part("주계약", PartKind.MAIN, 30),
    _part("표준하체인수특약", PartKind.RIDER, 10),
    _part("[별첨2] 표 28. 치아관련 질병 분류표", PartKind.APPENDIX, 3, BlockKind.TABLE),
    Part("목차", PartKind.GUIDE, (Article("목차", "", (Block("제1조 목적 " * 20, 1, BlockKind.TOC),)),)),
    Part("짧은 안내", PartKind.GUIDE, (Article("짧은 안내", "", (Block("짧다", 1, BlockKind.TEXT),)),)),
))


def test_sample_is_deterministic_for_seed():
    assert DevSetSampler().sample(DOC, 12, seed=7) == DevSetSampler().sample(DOC, 12, seed=7)


def test_sample_has_no_duplicates_and_requested_size():
    sample = DevSetSampler().sample(DOC, 12, seed=7)
    assert len(sample) == 12
    assert len({(s.part.name, s.block.page) for s in sample}) == 12


def test_sample_is_stratified_by_part_size():
    sample = DevSetSampler().sample(DOC, 12, seed=7)
    counts = {name: sum(1 for s in sample if s.part.name == name) for name in DOC.part_names()}
    assert counts["주계약"] > counts["표준하체인수특약"] >= 1
    assert counts["[별첨2] 표 28. 치아관련 질병 분류표"] >= 1


def test_sample_excludes_toc_and_short_blocks():
    names = {s.part.name for s in DevSetSampler().sample(DOC, 40, seed=1)}
    assert "목차" not in names and "짧은 안내" not in names


def test_assign_style_rules():
    main, rider, table = (DOC.part("주계약"), DOC.part("표준하체인수특약"),
                          DOC.part("[별첨2] 표 28. 치아관련 질병 분류표"))
    src = lambda part: SourceBlock(part, part.articles[0], part.articles[0].blocks[0])
    assert assign_style(src(table), 0) == ("분류표", False)
    assert assign_style(src(rider), 0) == ("특약 지정", True)
    assert assign_style(src(rider), 1)[1] is False
    assert {assign_style(src(main), i)[0] for i in range(3)} == {"일상 표현", "숫자·기간", "조건·예외"}
    assert {"일상 표현", "특약 지정", "숫자·기간", "조건·예외", "분류표", "복합 질문"} == set(QUESTION_STYLES)


def test_sample_excludes_given_source_pages():
    first = DevSetSampler().sample(DOC, 10, seed=7)
    used = {(s.part.name, s.block.page) for s in first}
    second = DevSetSampler().sample(DOC, 10, seed=8, exclude=used)
    assert not used & {(s.part.name, s.block.page) for s in second}


def test_sampler_minimum_block_length_is_configurable():
    long_only = DevSetSampler().sample(DOC, 40, seed=1, min_block_chars=10_000)
    assert long_only == []


def test_sampler_can_exclude_blocks_containing_given_evidence():
    target = DOC.part("주계약").articles[0].blocks[0]
    sample = DevSetSampler().sample(DOC, 43, seed=1, exclude_evidence=[target.text[:12]])
    assert target not in [s.block for s in sample] and len(sample) == 42
