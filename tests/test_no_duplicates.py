"""Guard against dead duplicate top-level definitions in the legacy modules.

The legacy files listed in D1 keep their public names, but each idea must have one
implementation (D2).  A later ``def`` silently shadows an earlier one, so the
earlier body is unreachable.  This test fails if such a duplicate comes back.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

LEGACY_MODULES = (
    "tmm.py",
    "angle.py",
    "wavevector.py",
    "fresnel.py",
    "reflect_transmit.py",
    "cascaded_matmul.py",
    "data.py",
    "analysis.py",
    "plots.py",
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "tmmax"


@pytest.mark.parametrize("module", LEGACY_MODULES)
def test_no_duplicate_top_level_function_names(module):
    tree = ast.parse((PACKAGE_ROOT / module).read_text(encoding="utf-8"))
    names = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    duplicates = {name: count for name, count in Counter(names).items() if count > 1}
    assert duplicates == {}, f"duplicate top-level functions in {module}: {duplicates}"
