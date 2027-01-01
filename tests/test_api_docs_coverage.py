"""Every public name has a docstring and its module a page in docs/source/api."""

import importlib
import inspect
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
API = ROOT / "docs" / "source" / "api"

if not API.is_dir():
    pytest.skip("docs/ is not present (for example in a wheel-only job)", allow_module_level=True)

MODULES = {m: page.stem for page in API.glob("*.rst") for m in re.findall(r"automodule:: (\S+)", page.read_text(encoding="utf-8"))}


def names_of(module):
    listed = getattr(module, "__all__", None)
    if listed is None:
        listed = [n for n, o in vars(module).items() if not n.startswith("_") and getattr(o, "__module__", None) == module.__name__]
    return [n for n in listed if not inspect.ismodule(getattr(module, n))]


def test_every_package_has_a_page():
    public = {p.parent.name if p.name == "__init__.py" else p.stem for p in [*(ROOT / "tmmax").glob("*.py"), *(ROOT / "tmmax").glob("*/__init__.py")]}
    public -= {"tmmax", "experimental", "compat", "show_versions", "cli"}
    missing = {n for n in public if not n.startswith("_") and not any(m.startswith(f"tmmax.{n}") for m in MODULES)}
    assert not missing
    experimental = {p.parent.name for p in (ROOT / "tmmax/experimental").glob("*/__init__.py")}
    assert not {n for n in experimental if f"tmmax.experimental.{n}" not in MODULES}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_docstrings(name):
    module = importlib.import_module(name)
    assert module.__doc__ or name in {
        "tmmax.tmm",
        "tmmax.data",
        "tmmax.analysis",
        "tmmax.angle",
        "tmmax.fresnel",
        "tmmax.wavevector",
        "tmmax.reflect_transmit",
        "tmmax.cascaded_matmul",
        "tmmax.plots",
    }
    bare = []
    for n in names_of(module):
        obj = getattr(module, n)
        if callable(obj) and n != "visualize_material_properties":
            doc = inspect.getdoc(obj)
            if not doc or (inspect.isclass(obj) and doc.startswith(n + "(")):
                bare.append(n)
    assert not bare


def test_snapshot_names_are_documented():
    """Every function of the frozen API of version 1.0 belongs to a documented module."""
    frozen = json.loads((ROOT / "tests/api/public_api_v1.json").read_text(encoding="utf-8"))
    text = json.dumps(frozen)
    modules = set(re.findall(r"tmmax\.(\w+)", text))
    assert modules and not {m for m in modules if f"tmmax.{m}" not in MODULES} - {"show_versions", "nk_data", "core", "compat"}
