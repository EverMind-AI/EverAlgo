"""Checks that the ``everalgo.user_memory.profile`` package keeps the layout its docstring describes.

- Its modules import one another in one direction only: ``_extractor`` over ``_stages``, ``_replies``, ``_render``,
  ``_do_not_record``, ``_pending``, ``_compact_ops`` and ``_merge``; ``_stages`` over ``_replies``; ``_do_not_record``
  over ``_pending`` and ``_merge``; ``_compact_ops`` and ``_pending`` over ``_merge`` and ``_items``;
  ``_render`` and ``_merge`` over ``_items`` alone, never each other; ``_sources`` over ``_pending``, ``_merge`` and
  ``_items``, re-exported by ``__init__`` beside ``_extractor``.
- Every logger in the package is the package's own, the name hosts collect the log contract under.

Imports are read from the source with ``ast``, so a check needs nothing importable beyond the package's location.
"""

from __future__ import annotations

import ast
from pathlib import Path

import everalgo.user_memory.profile as profile_package

_PACKAGE = "everalgo.user_memory.profile"
_PACKAGE_DIR = Path(profile_package.__file__).parent

#: The sibling modules each module may import; ``__init__`` re-exports from ``_extractor`` only.
_ALLOWED_SIBLINGS: dict[str, frozenset[str]] = {
    "__init__": frozenset({"_extractor", "_sources"}),
    "_extractor": frozenset(
        {"_stages", "_replies", "_render", "_do_not_record", "_pending", "_compact_ops", "_merge", "_items"}
    ),
    "_stages": frozenset({"_replies"}),
    # COMPACT and REGROUP operations, applied with _merge's item models, scrub and dedupe.
    "_compact_ops": frozenset({"_merge", "_items"}),
    # The do-not-record list, its quotes found as _pending finds an item's and its topics masked by _merge.
    "_do_not_record": frozenset({"_pending", "_merge"}),
    # The Episode item checks (quote, pending patterns), held entries passing _merge's scrub.
    "_pending": frozenset({"_merge", "_items"}),
    # What a host runs without the model when Episodes are deleted: items' sources, dates read as _pending reads them.
    "_sources": frozenset({"_items", "_merge", "_pending"}),
    "_replies": frozenset(),
    "_render": frozenset({"_items"}),
    "_merge": frozenset({"_items"}),
    "_items": frozenset(),
}


def _tree(module: str) -> ast.Module:
    return ast.parse((_PACKAGE_DIR / f"{module}.py").read_text(encoding="utf-8"))


def _sibling_imports(module: str) -> set[str]:
    siblings = set()
    for node in ast.walk(_tree(module)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == _PACKAGE:
            # ``from everalgo.user_memory.profile import _merge`` imports the sibling module itself.
            names = [f"{_PACKAGE}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        siblings |= {name.removeprefix(f"{_PACKAGE}.") for name in names if name.startswith(f"{_PACKAGE}.")}
    return siblings


def test_the_rule_covers_every_module_in_the_package() -> None:
    assert {path.stem for path in _PACKAGE_DIR.glob("*.py")} == set(_ALLOWED_SIBLINGS)


def test_modules_import_their_siblings_in_one_direction_only() -> None:
    offenders = {
        module: sorted(_sibling_imports(module) - allowed)
        for module, allowed in _ALLOWED_SIBLINGS.items()
        if _sibling_imports(module) - allowed
    }
    assert offenders == {}


def test_no_module_imports_its_siblings_relatively() -> None:
    relative = [
        module
        for module in _ALLOWED_SIBLINGS
        for node in ast.walk(_tree(module))
        if isinstance(node, ast.ImportFrom) and node.level > 0
    ]
    assert relative == []


def test_every_logger_in_the_package_is_the_package_logger() -> None:
    names = [
        (module, ast.unparse(call.args[0]) if call.args else "<none>")
        for module in _ALLOWED_SIBLINGS
        for call in ast.walk(_tree(module))
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "logging.getLogger"
    ]
    assert names, "the package logs nothing"
    assert {name for _, name in names} == {repr(_PACKAGE)}, names
