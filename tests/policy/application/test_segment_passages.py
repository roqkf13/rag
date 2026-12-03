from policy_rag.policy.application.use_cases import SegmentPassages
from policy_rag.policy.domain.model import (
    Article, Block, BlockKind, Part, PartKind, PolicyDocument, SegmentationPolicy,
)
from tests.policy.application.test_interpret_policy import InMemoryPolicyRepository


def test_segment_passages_loads_document_and_segments():
    repo = InMemoryPolicyRepository()
    repo.save(PolicyDocument((Part("주계약", PartKind.MAIN, (
        Article("주계약", "제1조 목적", (Block("제1조 목적\n이 계약의 목적입니다.", 1, BlockKind.TEXT),)),
    )),)))
    passages = SegmentPassages(repo).run(SegmentationPolicy())
    assert [(p.part_name, p.article_title, p.text) for p in passages] == [
        ("주계약", "제1조 목적", "제1조 목적\n이 계약의 목적입니다.")
    ]
