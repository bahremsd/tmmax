"""The stored sweeps of the interactive pages (DOC-09)."""

import importlib.util
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/source/_static/pv_widgets"

if not FOLDER.is_dir():
    pytest.skip("docs/ is not present", allow_module_level=True)

spec = importlib.util.spec_from_file_location("build_pv_widgets", ROOT / "docs/tools/build_pv_widgets.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


@pytest.mark.parametrize("path", sorted(FOLDER.glob("*.html")), ids=lambda p: p.stem)
def test_page(path):
    text = path.read_text(encoding="utf-8")
    assert path.stat().st_size < 400_000
    assert not [w for w in ('src="http', "https://", "fetch(", "import(") if w in text]  # no requests
    d = build.stored(path)
    data = np.array(d["data"])
    assert data.shape == (len(d["x"]), len(d["series"]), len(d["wavelength_nm"])) and len(d["jsc"]) == len(d["x"])
    np.testing.assert_allclose(data.sum(1), 1, atol=2.1e-3)  # energy, after rounding
    assert 0 <= d["start"] < len(d["x"]) and min(d["jsc"]) > 0
    assert (ROOT / f"docs/source/pv/{path.stem}.rst").exists()


@pytest.mark.slow
def test_numbers_are_current():
    for name, _, data in build.sweeps():
        old = build.stored(FOLDER / f"{name}.html")
        np.testing.assert_allclose(old["data"], data["data"], atol=build.TOLERANCE)
