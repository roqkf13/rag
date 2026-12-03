"""패키지 안의 import를 읽어 의존성 규칙 위반을 찾는 검사기(테스트 전용 도구).

판정 단위: 원천 모듈의 (컨텍스트, 계층) → 대상 모듈의 (컨텍스트, 계층).
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

BOUNDED_CONTEXTS = frozenset({"policy", "retrieval", "evaluation"})
SHARED_KERNEL = "shared"
ISOLATED_PAIR = frozenset({"retrieval", "evaluation"})
PUBLISHED_LANGUAGE = ("domain", "model")
INBOUND_PORTS = ("application", "ports", "inbound")
OUTBOUND_PORTS = ("application", "ports", "outbound")


@dataclass(frozen=True)
class ImportEdge:
    lineno: int
    target: str


def find_violations(package_root: Path) -> list[str]:
    package_root = Path(package_root)
    package = package_root.name
    violations: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        source = path.relative_to(package_root).parts
        for edge in _imports(path, package_root, package):
            reason = _violation(source, edge.target, package)
            if reason:
                rel = "/".join(source)
                violations.append(f"{rel}:{edge.lineno}: import {edge.target} — {reason}")
    return violations


def _module_name(source: tuple[str, ...], package: str) -> list[str]:
    parts = [package, *source[:-1], source[-1].removesuffix(".py")]
    return parts[:-1] if parts[-1] == "__init__" else parts


def _imports(path: Path, package_root: Path, package: str) -> list[ImportEdge]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    source = path.relative_to(package_root).parts
    module = _module_name(source, package)
    is_package = source[-1] == "__init__.py"
    edges: list[ImportEdge] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            edges.extend(ImportEdge(node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(node, module, is_package)
            for alias in node.names:
                candidate = f"{base}.{alias.name}" if base else alias.name
                target = candidate if _is_internal_module(candidate, package_root, package) else base
                edges.append(ImportEdge(node.lineno, target))
    return edges


def _resolve_from(node: ast.ImportFrom, module: list[str], is_package: bool) -> str:
    if node.level == 0:
        return node.module or ""
    anchor = module if is_package else module[:-1]
    anchor = anchor[: len(anchor) - (node.level - 1)]
    return ".".join([*anchor, *([node.module] if node.module else [])])


def _is_internal_module(dotted: str, package_root: Path, package: str) -> bool:
    parts = dotted.split(".")
    if parts[0] != package:
        return False
    rel = Path(*parts[1:]) if len(parts) > 1 else Path()
    return (package_root / rel).with_suffix(".py").exists() or (package_root / rel / "__init__.py").exists()


def _violation(source: tuple[str, ...], target: str, package: str) -> str | None:
    top = target.split(".")[0]
    if top != package:
        if top in sys.stdlib_module_names:
            return None
        return None if _layer(source) == "adapters" else "서드파티는 adapters/에서만"
    return _internal_violation(source, tuple(target.split(".")[1:]))


def _layer(source: tuple[str, ...]) -> str | None:
    return source[1] if len(source) > 2 else None


def _internal_violation(source: tuple[str, ...], target: tuple[str, ...]) -> str | None:
    head = source[0]
    if head == "bootstrap.py":
        return "bootstrap은 entrypoints를 모른다" if target[:1] == ("entrypoints",) else None
    if head == "entrypoints":
        return _entrypoint_violation(target)
    if head == SHARED_KERNEL:
        return _shared_violation(_layer(source), target)
    if head in BOUNDED_CONTEXTS:
        return _context_violation(head, _layer(source), target)
    return "패키지 루트 모듈은 내부 모듈을 import하지 않는다"


def _entrypoint_violation(target: tuple[str, ...]) -> str | None:
    if target == ("bootstrap",):
        return None
    if target[1:4] == INBOUND_PORTS or target[1:3] == PUBLISHED_LANGUAGE:
        return None
    if target[:2] == (SHARED_KERNEL, "domain"):
        return None
    return "entrypoints는 bootstrap·인바운드 포트·도메인 모델만"


def _shared_violation(layer: str | None, target: tuple[str, ...]) -> str | None:
    if target[:2] == (SHARED_KERNEL, "domain"):
        return None
    if layer == "adapters" and target[:2] == (SHARED_KERNEL, "adapters"):
        return None
    return "공유 커널 domain은 공유 커널 domain만"


def _context_violation(context: str, layer: str | None, target: tuple[str, ...]) -> str | None:
    if not target:
        return "패키지 루트 import 금지"
    if target[:2] == (SHARED_KERNEL, "domain"):
        return None
    if target[0] == SHARED_KERNEL:
        return None if layer == "adapters" else "공유 커널 adapters는 adapters에서만"
    if target[0] != context:
        if frozenset({context, target[0]}) == ISOLATED_PAIR:
            return "retrieval ↔ evaluation은 서로 모른다"
        return None if target[1:3] == PUBLISHED_LANGUAGE else "다른 컨텍스트는 domain/model만"
    target_layer = target[1] if len(target) > 1 else None
    allowed = {
        "domain": {"domain"},
        "application": {"domain", "application"},
        "adapters": {"domain", "adapters"},
    }.get(layer or "domain", {"domain"})
    if layer == "adapters" and target[1:4] == OUTBOUND_PORTS:
        return None
    if target_layer in allowed:
        return None
    return f"{layer or '컨텍스트 루트'} → {target_layer} 금지"
