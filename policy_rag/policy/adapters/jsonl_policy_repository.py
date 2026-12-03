"""드리븐 어댑터: 약관 구조를 JSON Lines(조항 한 줄)로 저장·복원한다."""
from pathlib import Path

from policy_rag.policy.domain.model import Article, Block, BlockKind, Part, PartKind, PolicyDocument
from policy_rag.shared.adapters.jsonl import read_jsonl, write_jsonl


class JsonlPolicyRepository:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def save(self, document: PolicyDocument) -> None:
        write_jsonl(self._path, (
            {
                "part": part.name,
                "part_kind": part.kind.name,
                "title": article.title,
                "blocks": [{"text": b.text, "page": b.page, "kind": b.kind.value} for b in article.blocks],
            }
            for part in document.parts
            for article in part.articles
        ))

    def load(self) -> PolicyDocument:
        parts: dict[str, tuple[PartKind, list[Article]]] = {}
        for row in read_jsonl(self._path):
            blocks = tuple(Block(b["text"], b["page"], BlockKind(b["kind"])) for b in row["blocks"])
            kind, articles = parts.setdefault(row["part"], (PartKind[row["part_kind"]], []))
            articles.append(Article(row["part"], row["title"], blocks))
        return PolicyDocument(tuple(Part(name, kind, tuple(arts)) for name, (kind, arts) in parts.items()))
