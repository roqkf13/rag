"""의존성 규칙(헥사고날 + 클린 아키텍처 + DDD 컨텍스트 경계)을 import 검사로 강제한다.

규칙 요약 (docs/plans/2026-12-01-rag-contest.md 「Global Constraints」):
- 서드파티를 import하는 곳은 `adapters/`뿐이다.
- `domain/`은 같은 컨텍스트 domain, `shared/domain`, 다른 컨텍스트의 `domain/model`만 안다.
- `application/`은 거기에 같은 컨텍스트 `application/`을 더 안다.
- `adapters/`는 같은 컨텍스트 domain·`application/ports/outbound`·`shared/`를 안다.
- 어댑터를 import하는 곳은 `bootstrap.py`뿐이다.
- `entrypoints/`는 `bootstrap`, 인바운드 포트, 도메인 모델만 안다.
- `retrieval` ↔ `evaluation`은 서로 import하지 않는다.
"""
from pathlib import Path

from tests.architecture.dependency_rule import find_violations

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "policy_rag"


def _write(root: Path, rel: str, source: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for parent in [path.parent, *path.parent.parents]:
        if parent == root.parent:
            break
        (parent / "__init__.py").touch()
    path.write_text(source, encoding="utf-8")


def test_real_package_has_no_violations():
    assert find_violations(PACKAGE_ROOT) == []


def test_detects_third_party_import_in_domain(tmp_path):
    root = tmp_path / "policy_rag"
    _write(root, "policy/domain/model.py", "import numpy\n")
    violations = find_violations(root)
    assert len(violations) == 1
    assert "policy/domain/model.py:1" in violations[0]


def test_detects_entrypoint_importing_adapter(tmp_path):
    root = tmp_path / "policy_rag"
    _write(root, "retrieval/adapters/bm25_kiwi.py", "")
    _write(root, "entrypoints/cli.py", "from policy_rag.retrieval.adapters import bm25_kiwi\n")
    violations = find_violations(root)
    assert any("entrypoints/cli.py:1" in v for v in violations)


def test_detects_adapter_import_outside_bootstrap(tmp_path):
    root = tmp_path / "policy_rag"
    _write(root, "policy/adapters/pymupdf_reader.py", "")
    _write(root, "policy/application/use_cases.py",
           "from policy_rag.policy.adapters.pymupdf_reader import X\n")
    _write(root, "bootstrap.py", "from policy_rag.policy.adapters.pymupdf_reader import X\n")
    violations = find_violations(root)
    assert len(violations) == 1
    assert "policy/application/use_cases.py:1" in violations[0]


def test_detects_retrieval_importing_evaluation(tmp_path):
    root = tmp_path / "policy_rag"
    _write(root, "evaluation/domain/model.py", "")
    _write(root, "retrieval/domain/services.py", "from policy_rag.evaluation.domain import model\n")
    violations = find_violations(root)
    assert any("retrieval/domain/services.py:1" in v for v in violations)


def test_detects_relative_import_into_application_from_domain(tmp_path):
    root = tmp_path / "policy_rag"
    _write(root, "policy/application/ports/outbound.py", "")
    _write(root, "policy/domain/services.py", "from ..application.ports import outbound\n")
    violations = find_violations(root)
    assert any("policy/domain/services.py:1" in v for v in violations)


def test_allows_published_language_and_shared_kernel(tmp_path):
    root = tmp_path / "policy_rag"
    _write(root, "policy/domain/model.py", "")
    _write(root, "shared/domain/text.py", "")
    _write(root, "shared/adapters/llm_cache.py", "import anthropic\n")
    _write(root, "retrieval/domain/services.py",
           "from __future__ import annotations\nimport re\n"
           "from policy_rag.policy.domain.model import Passage\n"
           "from policy_rag.shared.domain.text import normalize\n")
    _write(root, "evaluation/adapters/haiku_question_writer.py",
           "from policy_rag.shared.adapters.llm_cache import CachedHaiku\n"
           "from policy_rag.evaluation.application.ports.outbound import QuestionWriter\n")
    _write(root, "entrypoints/cli.py",
           "import argparse\nfrom policy_rag.bootstrap import build\n"
           "from policy_rag.retrieval.application.ports.inbound import RetrievePassagesPort\n")
    assert find_violations(root) == []
