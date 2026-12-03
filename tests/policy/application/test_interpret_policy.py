from policy_rag.policy.application.use_cases import InterpretPolicy
from policy_rag.policy.domain.model import OutlineEntry, PolicyDocument
from tests.policy.domain.fakes import heading, line


class FakeReader:
    def __init__(self):
        self.calls = []

    def read_lines(self, path):
        self.calls.append(("lines", path))
        return [heading(1, 100, "제1조  목적"), line(1, 130, "이 계약의 목적입니다.")]

    def read_outline(self, path):
        self.calls.append(("outline", path))
        return [OutlineEntry("제1관 목적", 1)]


class InMemoryPolicyRepository:
    def __init__(self):
        self.saved: PolicyDocument | None = None

    def save(self, document):
        self.saved = document

    def load(self):
        return self.saved


def test_interpret_policy_reads_interprets_and_saves():
    reader, repo = FakeReader(), InMemoryPolicyRepository()
    document = InterpretPolicy(reader, repo).run("policy.pdf")
    assert reader.calls == [("lines", "policy.pdf"), ("outline", "policy.pdf")]
    assert repo.saved == document
    assert document.part("주계약").articles[0].title == "제1조 목적"
