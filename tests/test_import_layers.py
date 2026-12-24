"""Static AST import-layer gate enforcing `tests/_import_policy.py`."""

from __future__ import annotations

import ast
import fnmatch
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _import_policy import (  # noqa: E402
    ENV_FORBIDDEN,
    GUARDED_IMPORT_EXEMPT,
    INTERNAL_PACKAGE,
    LAYERS,
    POLICY_FILE,
    SCOPE,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"


@dataclass(frozen=True)
class ImportRef:
    line: int
    target: str
    guarded: bool
    dynamic: bool = False


_TRY_NODE_TYPES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


@dataclass(frozen=True)
class Violation:
    file: str
    line: int
    source: str
    imported: str
    rule: str
    detail: str


def module_key(path: Path, src_root: Path) -> tuple[str, bool]:
    """Return (dotted_module_name, is_package) for a Python source file under `src_root`."""
    rel = path.relative_to(src_root)
    is_pkg = rel.name == "__init__.py"
    parts = list(rel.with_suffix("").parts)
    if is_pkg:
        parts = parts[:-1]
    return ".".join(parts), is_pkg


def _resolve_import_from(
    node: ast.ImportFrom,
    current_module: str,
    is_package: bool,
) -> list[str]:
    if node.level == 0:
        base = node.module or ""
        if not base:
            return []
        # Include `base.alias` for package-root imports like `from agent_memory import service`
        # so submodule imports cannot bypass layer allowlists via the package root.
        targets: list[str] = []
        for alias in node.names:
            if alias.name == "*":
                targets.append(base)
            else:
                targets.append(f"{base}.{alias.name}")
        return targets or [base]

    pkg_parts = current_module.split(".") if is_package else current_module.split(".")[:-1]
    ascend = node.level - 1
    if ascend > len(pkg_parts):
        return [f"{'.' * node.level}{node.module or ''}"]
    prefix = pkg_parts[: len(pkg_parts) - ascend]
    if node.module:
        base = ".".join([*prefix, node.module])
        targets = []
        for alias in node.names:
            if alias.name == "*":
                targets.append(base)
            else:
                targets.append(f"{base}.{alias.name}")
        return targets or [base]
    # `from . import foo, bar`
    targets = []
    for alias in node.names:
        if alias.name == "*":
            if prefix:
                targets.append(".".join(prefix))
        else:
            targets.append(".".join([*prefix, alias.name]))
    return targets


def _extract_dynamic_import_call(node: ast.Call) -> tuple[bool, str | None]:
    """Detect `importlib.import_module(...)`, `import_module(...)`, or `__import__(...)` calls."""
    func = node.func
    is_dyn = False
    if isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}:
        is_dyn = True
    elif isinstance(func, ast.Attribute) and func.attr == "import_module":
        is_dyn = True
    if not is_dyn:
        return False, None
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        return True, node.args[0].value
    return True, None


def iter_imports(tree: ast.AST, current_module: str, is_package: bool) -> Iterator[ImportRef]:
    """Walk AST yielding Import / ImportFrom and dynamic import calls, tracking try/except* guards."""

    def _walk(node: ast.AST, in_try: bool) -> Iterator[ImportRef]:
        if isinstance(node, _TRY_NODE_TYPES):
            for child in ast.iter_child_nodes(node):
                yield from _walk(child, True)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                yield ImportRef(line=node.lineno, target=alias.name, guarded=in_try)
            return

        if isinstance(node, ast.ImportFrom):
            for target in _resolve_import_from(node, current_module, is_package):
                yield ImportRef(line=node.lineno, target=target, guarded=in_try)
            return

        if isinstance(node, ast.Call):
            is_dyn, static_target = _extract_dynamic_import_call(node)
            if is_dyn:
                yield ImportRef(
                    line=node.lineno,
                    target=static_target or "<dynamic>",
                    guarded=in_try,
                    dynamic=True,
                )

        for child in ast.iter_child_nodes(node):
            yield from _walk(child, in_try)

    yield from _walk(tree, False)


def _matches_prefix(target: str, prefix: str) -> bool:
    if prefix == "*":
        return True
    if prefix.endswith(".*"):
        base = prefix[:-2]
        return target == base or target.startswith(base + ".")
    return target == prefix or target.startswith(prefix + ".")


def allowed_for(source_module: str, layers: dict[str, list[str]] = LAYERS) -> list[str] | None:
    if source_module in layers:
        return layers[source_module]
    matched = [
        (len(pat), pat)
        for pat in layers
        if ("*" in pat or "?" in pat) and fnmatch.fnmatchcase(source_module, pat)
    ]
    if not matched:
        return None
    matched.sort(reverse=True)
    return layers[matched[0][1]]


def check_source(
    source_text: str,
    *,
    file_label: str,
    source_module: str,
    is_package: bool = False,
    layers: dict[str, list[str]] = LAYERS,
    env_forbidden: list[dict[str, object]] = ENV_FORBIDDEN,
    guarded_exempt: dict[tuple[str, str], str] = GUARDED_IMPORT_EXEMPT,
    seen_guarded_keys: set[tuple[str, str]] | None = None,
) -> list[Violation]:
    tree = ast.parse(source_text, filename=file_label)
    violations: list[Violation] = []
    allowed = allowed_for(source_module, layers)
    if allowed is None:
        violations.append(
            Violation(
                file=file_label,
                line=1,
                source=source_module,
                imported="<module>",
                rule=f"{POLICY_FILE}:LAYERS",
                detail=f'"{source_module}" did not match any rule in {POLICY_FILE} (default-deny)',
            )
        )
        return violations

    for ref in iter_imports(tree, source_module, is_package):
        if ref.dynamic and ref.target == "<dynamic>":
            violations.append(
                Violation(
                    file=file_label,
                    line=ref.line,
                    source=source_module,
                    imported=ref.target,
                    rule=f"{POLICY_FILE}:DYNAMIC_IMPORT",
                    detail=(
                        f'Dynamic non-literal import call in "{source_module}" is forbidden by {POLICY_FILE}'
                    ),
                )
            )
            continue

        is_internal = ref.target == INTERNAL_PACKAGE or ref.target.startswith(INTERNAL_PACKAGE + ".")

        if is_internal:
            if not any(_matches_prefix(ref.target, pat) for pat in allowed):
                violations.append(
                    Violation(
                        file=file_label,
                        line=ref.line,
                        source=source_module,
                        imported=ref.target,
                        rule=f"{POLICY_FILE}:LAYERS[{source_module}]",
                        detail=(
                            f'"{source_module}" -> "{ref.target}" is forbidden by {POLICY_FILE} '
                            f"(allowed: {allowed})"
                        ),
                    )
                )

        # Capability-axis external bans (applies to both direct and guarded imports).
        for ban in env_forbidden:
            scope_pat = str(ban["scope"])
            exempt = list(ban.get("exempt", []))  # type: ignore[arg-type]
            if not fnmatch.fnmatchcase(source_module, scope_pat):
                continue
            if any(fnmatch.fnmatchcase(source_module, ex) for ex in exempt):
                continue
            for forbidden_prefix in ban["forbidden"]:  # type: ignore[union-attr]
                if _matches_prefix(ref.target, str(forbidden_prefix)):
                    violations.append(
                        Violation(
                            file=file_label,
                            line=ref.line,
                            source=source_module,
                            imported=ref.target,
                            rule=f"{POLICY_FILE}:ENV_FORBIDDEN[{ban['id']}]",
                            detail=(
                                f'"{source_module}" -> "{ref.target}" is forbidden by {POLICY_FILE} '
                                f"(capability rule '{ban['id']}': {ban['why']})"
                            ),
                        )
                    )

        # Guarded `try/except` or `try/except*` imports (including fallback branches) must be exempted.
        if ref.guarded:
            matched_key = next(
                (
                    k
                    for k, why in guarded_exempt.items()
                    if k[0] == source_module and _matches_prefix(ref.target, k[1]) and why.strip()
                ),
                None,
            )
            if matched_key is not None:
                if seen_guarded_keys is not None:
                    seen_guarded_keys.add(matched_key)
            else:
                violations.append(
                    Violation(
                        file=file_label,
                        line=ref.line,
                        source=source_module,
                        imported=ref.target,
                        rule=f"{POLICY_FILE}:GUARDED_IMPORT_EXEMPT",
                        detail=(
                            f'Guarded try/except import "{source_module}" -> "{ref.target}" '
                            f"is not registered in {POLICY_FILE}:GUARDED_IMPORT_EXEMPT"
                        ),
                    )
                )

    return violations


def check_tree(
    repo_root: Path = REPO_ROOT,
    scope: tuple[str, ...] = SCOPE,
) -> tuple[list[Violation], int, set[str], set[tuple[str, str]]]:
    src_root = repo_root / "src"
    violations: list[Violation] = []
    scanned_modules: set[str] = set()
    seen_guarded: set[tuple[str, str]] = set()
    file_count = 0

    for rel_dir in scope:
        base_dir = repo_root / rel_dir
        for py_path in sorted(base_dir.rglob("*.py")):
            file_count += 1
            mod_name, is_pkg = module_key(py_path, src_root)
            scanned_modules.add(mod_name)
            rel_label = py_path.relative_to(repo_root).as_posix()
            violations.extend(
                check_source(
                    py_path.read_text(encoding="utf-8"),
                    file_label=rel_label,
                    source_module=mod_name,
                    is_package=is_pkg,
                    seen_guarded_keys=seen_guarded,
                )
            )

    return violations, file_count, scanned_modules, seen_guarded


def render_violation(v: Violation) -> str:
    return f"{v.file}:{v.line} [{v.source}] {v.detail} (rule: {v.rule})"


def test_import_layers() -> None:
    violations, file_count, scanned_modules, seen_guarded = check_tree()
    assert file_count > 0, f"Import layer gate scanned 0 files under {SCOPE}; check SCOPE config."

    if violations:
        formatted = "\n".join(render_violation(v) for v in violations)
        raise AssertionError(f"Import layer violations found ({len(violations)}):\n{formatted}")

    # Anti-rot checks: policy tables must stay synchronized with real modules and real guarded imports.
    stale_layers = sorted(
        k for k in LAYERS if "*" not in k and "?" not in k and k not in scanned_modules
    )
    assert not stale_layers, (
        f"Stale entries in {POLICY_FILE}:LAYERS not matching any module: {stale_layers}"
    )

    stale_exemptions = sorted(k for k in GUARDED_IMPORT_EXEMPT if k not in seen_guarded)
    assert not stale_exemptions, (
        f"Stale entries in {POLICY_FILE}:GUARDED_IMPORT_EXEMPT no longer present in code: {stale_exemptions}"
    )


def test_import_gate_rejects_unregistered_cross_layer_and_try_fallback() -> None:
    """Negative tests confirming default-deny, guarded fallback detection, and capability bans."""
    # 1. Cross-layer reverse import (service -> mcp_server)
    v_cross = check_source(
        "from agent_memory.mcp_server import build_mcp_server\n",
        file_label="src/agent_memory/service.py",
        source_module="agent_memory.service",
    )
    assert len(v_cross) == 1
    assert POLICY_FILE in render_violation(v_cross[0])

    # 2. Unregistered new module fails default-deny with 'did not match any rule'
    v_unreg = check_source(
        "import os\n",
        file_label="src/agent_memory/brand_new_module.py",
        source_module="agent_memory.brand_new_module",
    )
    assert len(v_unreg) == 1
    assert "did not match any rule" in v_unreg[0].detail

    # 3. Unregistered try/except fallback import (both try body and except fallback caught)
    v_guarded = check_source(
        "try:\n    import ujson as json_mod\nexcept ImportError:\n    import json as json_mod\n",
        file_label="src/agent_memory/schema.py",
        source_module="agent_memory.schema",
    )
    assert len(v_guarded) == 2
    assert all("GUARDED_IMPORT_EXEMPT" in v.rule for v in v_guarded)

    # 4. Relative import bypassing layer rule in try/except
    v_rel = check_source(
        "try:\n    from . import service\nexcept Exception:\n    service = None\n",
        file_label="src/agent_memory/schema.py",
        source_module="agent_memory.schema",
    )
    assert any(v.imported == "agent_memory.service" and "LAYERS" in v.rule for v in v_rel)
    assert any(v.imported == "agent_memory.service" and "GUARDED_IMPORT_EXEMPT" in v.rule for v in v_rel)

    # 5. Capability-axis GPU ban & ONNX isolation
    v_gpu = check_source(
        "import torch\n",
        file_label="src/agent_memory/retriever.py",
        source_module="agent_memory.retriever",
    )
    assert len(v_gpu) == 1
    assert "no-gpu-frameworks" in v_gpu[0].rule

    v_onnx = check_source(
        "import onnxruntime\n",
        file_label="src/agent_memory/retriever.py",
        source_module="agent_memory.retriever",
    )
    assert len(v_onnx) == 1
    assert "isolate-offline-onnx-stack" in v_onnx[0].rule

    # 6. Package-root submodule import (`from agent_memory import service`) cannot bypass allowlist
    v_pkg_root = check_source(
        "from agent_memory import service\n",
        file_label="src/agent_memory/schema.py",
        source_module="agent_memory.schema",
    )
    assert len(v_pkg_root) == 1
    assert v_pkg_root[0].imported == "agent_memory.service"

    # 7. Dynamic imports (`importlib.import_module` / `__import__`) and `except*` (TryStar) are enforced
    v_dyn_static = check_source(
        'import importlib\nimportlib.import_module("agent_memory.service")\n__import__("torch")\n',
        file_label="src/agent_memory/schema.py",
        source_module="agent_memory.schema",
    )
    assert any(v.imported == "agent_memory.service" for v in v_dyn_static)
    assert any(v.imported == "torch" and "no-gpu-frameworks" in v.rule for v in v_dyn_static)

    v_dyn_var = check_source(
        "import importlib\nname = 'agent_memory.service'\nimportlib.import_module(name)\n",
        file_label="src/agent_memory/schema.py",
        source_module="agent_memory.schema",
    )
    assert any("DYNAMIC_IMPORT" in v.rule for v in v_dyn_var)

    v_trystar = check_source(
        "try:\n    import ujson\nexcept* ImportError:\n    import json\n",
        file_label="src/agent_memory/schema.py",
        source_module="agent_memory.schema",
    )
    assert len(v_trystar) == 2
    assert all("GUARDED_IMPORT_EXEMPT" in v.rule for v in v_trystar)
