from policy_rag.policy.application.use_cases import ExpandPassages
from tests.policy.application.test_interpret_policy import InMemoryPolicyRepository
from tests.policy.domain.test_passage_expander import BODY, _doc, _passage


class CountingRepository(InMemoryPolicyRepository):
    def __init__(self):
        super().__init__()
        self.loads = 0

    def load(self):
        self.loads += 1
        return super().load()


def test_expand_passages_loads_document_once_and_widens_each():
    repo = CountingRepository()
    repo.save(_doc())
    use_case = ExpandPassages(repo, target_len=500)
    first = use_case.run([_passage(BODY[400:600])])
    second = use_case.run([_passage(BODY[100:200]), _passage(BODY[700:800])])
    assert [len(p.text) for p in first + second] == [500, 500, 500]
    assert repo.loads == 1
