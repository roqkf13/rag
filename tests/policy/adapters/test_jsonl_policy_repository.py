from policy_rag.policy.adapters.jsonl_policy_repository import JsonlPolicyRepository
from policy_rag.policy.domain.model import Article, Block, BlockKind, Part, PartKind, PolicyDocument


def test_round_trip_preserves_document(tmp_path):
    document = PolicyDocument((
        Part("주계약", PartKind.MAIN, (
            Article("주계약", "", (Block("머리말", 1, BlockKind.TOC),)),
            Article("주계약", "제1조 목적", (Block("본문", 1, BlockKind.TEXT), Block("A | B", 2, BlockKind.TABLE))),
        )),
        Part("보철치료보장특약A10(무배당, 갱신형)", PartKind.RIDER, (
            Article("보철치료보장특약A10(무배당, 갱신형)", "제1조 목적", (Block("특약 본문", 3, BlockKind.TEXT),)),
        )),
    ))
    repo = JsonlPolicyRepository(tmp_path / "policy.jsonl")
    repo.save(document)
    assert repo.load() == document
