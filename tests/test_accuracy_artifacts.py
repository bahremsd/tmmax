"""Sanity checks on the committed TEST-09 accuracy artifacts.

The JSON is the single source of the accuracy page: it must carry a
``schema_version``, both precisions must cover the same fixed cases (including
1000 layers and a case with 400+ layers), the current float32 and x64 files must
be clean after the FIX issues, and the generated RST block must equal the text
``report.py`` produces from the committed JSON (so no number is typed by hand).

``report.py`` is loaded by file path with a private module name.  This module
never inserts ``benchmarks/accuracy`` into ``sys.path`` and never registers the
generic names ``cases`` or ``report`` in ``sys.modules``, so it cannot shadow
modules that other tests import later in the same session.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "benchmarks" / "accuracy" / "report.py"
_MODULE_NAME = "_tmmax_accuracy_report"


def _load_report():
    """Import ``report.py`` by path under a private name, without sys.path changes."""
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, REPORT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_MODULE_NAME, None)
        raise
    return module


report = _load_report()
F32 = report.RESULTS_DIR / "results_f32.json"
X64 = report.RESULTS_DIR / "results_x64.json"


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_report_module_does_not_pollute_sys_modules():
    assert "report" not in sys.modules, "the generic name 'report' leaked into sys.modules"
    assert "cases" not in sys.modules, "the generic name 'cases' leaked into sys.modules"
    accuracy_dir = str(ROOT / "benchmarks" / "accuracy")
    leaked = [entry for entry in sys.path if Path(entry or ".").resolve() == Path(accuracy_dir)]
    assert not leaked, f"benchmarks/accuracy left on sys.path: {leaked}"


def test_committed_files_exist():
    assert F32.is_file(), f"missing {F32}"
    assert X64.is_file(), f"missing {X64}"


@pytest.mark.parametrize("path", [F32, X64])
def test_schema_and_keys(path):
    document = _load(path)
    assert document["schema_version"] == 1
    assert "tool" in document and "cases" in document
    for case in document["cases"]:
        for key in ("id", "n_layers", "status", "n_nan", "n_inf", "lossless"):
            assert key in case, f"{path.name}/{case.get('id')}: missing {key}"


def test_same_fixed_cases_and_layer_span():
    f32 = _load(F32)
    x64 = _load(X64)
    ids_f32 = [case["id"] for case in f32["cases"]]
    ids_x64 = [case["id"] for case in x64["cases"]]
    assert ids_f32 == ids_x64
    layers = {case["n_layers"] for case in f32["cases"]}
    assert 1000 in layers, "the fixed case set must reach 1000 layers"
    assert max(layers) >= 400


@pytest.mark.parametrize("path", [F32, X64])
def test_current_runs_are_clean(path):
    document = _load(path)
    for case in document["cases"]:
        assert case["status"] == "ok", f"{path.name}/{case['id']}: {case['status']}"
        assert case["n_nan"] == 0, f"{path.name}/{case['id']}: {case['n_nan']} NaN"
        assert case["n_inf"] == 0, f"{path.name}/{case['id']}: {case['n_inf']} Inf"


def test_precision_labels():
    f32 = _load(F32)
    x64 = _load(X64)
    assert f32["tool"]["precision"] == "float32"
    assert f32["tool"]["jax_enable_x64"] is False
    assert x64["tool"]["precision"] == "float64"
    assert x64["tool"]["jax_enable_x64"] is True


def test_energy_error_only_for_lossless_cases():
    for path in (F32, X64):
        document = _load(path)
        for case in document["cases"]:
            if case.get("status") != "ok":
                continue
            if case["lossless"]:
                assert case["energyErr"] is not None, f"{case['id']}: lossless without energyErr"
            else:
                assert case["energyErr"] is None, f"{case['id']}: energyErr on a lossy case"


def test_generated_block_matches_json():
    f32 = _load(F32)
    x64 = _load(X64)
    before = _load(report.BEFORE_DIR / "results_f32.json")
    expected = report.render("docs/source", f32, x64, before).strip()
    actual = report.block_from_rst(ROOT / "docs" / "source" / "user_guide" / "accuracy.rst")
    assert actual == expected, "docs/source/user_guide/accuracy.rst is stale; re-run benchmarks/accuracy/report.py"
    for case in f32["cases"]:
        assert case["id"] in actual, f"{case['id']} missing from the generated tables"
    for key in ("brewster", "tir", "normal", "energy"):
        assert key in actual, f"the generated block is missing the {key!r} rows"


def test_historical_files_keep_the_failures():
    before_f32 = _load(report.BEFORE_DIR / "results_f32.json")
    before_x64 = _load(report.BEFORE_DIR / "results_x64.json")
    assert any((case.get("n_nan") or 0) > 0 for case in before_f32["cases"])
    assert any(case["status"] != "ok" for case in before_x64["cases"])
