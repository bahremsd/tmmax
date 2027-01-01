"""The declared dependencies are exactly the imported ones (INFRA-06). Works on a checkout and on an installed wheel."""

import ast
import importlib.metadata
import pathlib
import re
import sys
import tomllib

import pytest

import tmmax

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _requirements(lines):
    return {re.match(r"[A-Za-z0-9_.-]+", line)[0].lower() for line in lines}


def _module_level_imports(tree):
    """Imports that run with ``import``; the ones inside functions, ``try`` blocks and type checking are optional."""
    for node in tree.body:
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module


def _declared():
    toml = ROOT / "pyproject.toml"
    if toml.exists():
        return _requirements(tomllib.loads(toml.read_text(encoding="utf-8"))["project"]["dependencies"])
    return _requirements(r for r in importlib.metadata.requires("tmmax") if "extra ==" not in r)


def test_imports_match_declared_dependencies():
    used, optional = set(), set()
    for path in pathlib.Path(tmmax.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        used |= {m.split(".")[0] for m in _module_level_imports(tree)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                optional |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                optional.add(node.module.split(".")[0])
    ours = set(sys.stdlib_module_names) | {"tmmax", "__future__"}
    assert used - ours <= _declared()  # nothing is imported that is not declared
    assert _declared() <= optional  # nothing is declared that is never imported


def test_extras_mirror_the_dependency_groups():
    toml = ROOT / "pyproject.toml"
    if not toml.exists():
        pytest.skip("needs a checkout")
    data = tomllib.loads(toml.read_text(encoding="utf-8"))
    extras, groups = data["project"]["optional-dependencies"], data["dependency-groups"]

    def flat(name):
        out = []
        for item in groups[name]:
            out += flat(item["include-group"]) if isinstance(item, dict) else [item]
        return out

    assert extras["test"] == groups["test"] and extras["docs"] == groups["docs"]
    assert set(extras["dev"]) == set(flat("dev")) - set(groups["test"])
    assert data["project"]["requires-python"] == ">=3.11" and "scipy" not in _declared()


def test_type_marker_is_shipped():
    assert (pathlib.Path(tmmax.__file__).parent / "py.typed").exists()
