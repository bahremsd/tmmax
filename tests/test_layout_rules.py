"""Layer rules of the new packages, checked on the source text (CORE-01)."""

import ast
import importlib
from pathlib import Path

import pytest

import tmmax

ROOT = Path(tmmax.__file__).resolve().parent
LEGACY = {"tmm", "angle", "wavevector", "fresnel", "reflect_transmit", "cascaded_matmul", "data", "analysis", "plots"}
LEGACY_FILES = {f"{name}.py" for name in LEGACY} | {"__init__.py", "__main__.py", "_deprecation.py", "_tables.py", "_versions.py"}
# Edge helpers that existed before the layer rules (MAT-01, MAT-03, COMPAT-01).
MAY_IMPORT_LEGACY = {"materials/range_check.py", "compat/tmm.py"}
MAY_TOUCH_FILES = {"materials/validate.py"}
PLOT_LAYERS = {"plot", "apps"}
FILE_MODULES = {"os", "pathlib", "urllib", "requests", "shutil", "tempfile"}

NEW_FILES = sorted(p for p in ROOT.rglob("*.py") if not (p.parent == ROOT and p.name in LEGACY_FILES) and "nk_data" not in p.parts)


def _rel(path):
    return path.relative_to(ROOT).as_posix()


def _imports(path):
    """Absolute dotted names of everything ``path`` imports, at any depth."""
    package = ["tmmax", *path.relative_to(ROOT).parent.parts]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            prefix = ".".join([*base, *([node.module] if node.module else [])])
            yield prefix
            yield from (f"{prefix}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize("path", NEW_FILES, ids=_rel)
def test_module_defines_all(path):
    dotted = ".".join(["tmmax", *path.relative_to(ROOT).with_suffix("").parts]).removesuffix(".__init__")
    module = importlib.import_module(dotted)
    assert isinstance(getattr(module, "__all__", None), (list, tuple)), f"{dotted} needs __all__"
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == []


@pytest.mark.parametrize("path", NEW_FILES, ids=_rel)
def test_no_legacy_import(path):
    if _rel(path) in MAY_IMPORT_LEGACY:
        pytest.skip("documented edge helper")
    bad = [name for name in _imports(path) if name.startswith("tmmax.") and name.split(".")[1] in LEGACY]
    assert bad == []


@pytest.mark.parametrize("path", NEW_FILES, ids=_rel)
def test_plotting_and_files_stay_at_the_edge(path):
    layer = _rel(path).split("/")[0]
    names = {name.split(".")[0] for name in _imports(path)}
    if layer not in PLOT_LAYERS:
        assert not {"matplotlib", "pandas"} & names
    if layer in {"core", "materials", "stack"} and _rel(path) not in MAY_TOUCH_FILES:
        assert not FILE_MODULES & names


def test_lazy_names():
    for name in tmmax._LAZY:
        assert getattr(tmmax, name) is not None
    assert set(tmmax._LAZY) <= set(dir(tmmax))
    assert not hasattr(tmmax, "nonsense")
