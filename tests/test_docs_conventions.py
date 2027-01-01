"""The conventions page and its tests name the same statements."""

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_every_statement_has_its_test():
    page = (ROOT / "docs/source/user_guide/conventions.rst").read_text(encoding="utf-8")
    ids = re.findall(r"^   \* - (C\d\d)$", page, re.M)
    named = re.findall(r"``(test_C\d\d_\w+)``", page)
    tree = ast.parse((ROOT / "tests/test_conventions.py").read_text(encoding="utf-8"))
    tests = [f.name for f in tree.body if isinstance(f, ast.FunctionDef) and f.name.startswith("test_C")]
    assert len(ids) == len(set(ids)) == 16
    assert sorted(named) == sorted(tests)
    assert sorted(ids) == sorted(name[5:8] for name in tests)


def test_named_tests_exist():
    """Every ``tests/file.py::test_name`` in the documentation is a real test."""
    found = 0
    for page in (ROOT / "docs/source").rglob("*.rst"):
        for path, name in re.findall(r"``(tests/[\w/]+\.py)::(\w+)``", page.read_text(encoding="utf-8")):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            assert name in {f.name for f in tree.body if isinstance(f, ast.FunctionDef)}, f"{page.name}: {path}::{name}"
            found += 1
    assert found > 10
