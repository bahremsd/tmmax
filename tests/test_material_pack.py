"""Named materials of the package (MAT-07, MAT-08) and the catalogue tools (MAT-10)."""

import hashlib
import json
import pathlib

import numpy as np
import pytest
import tmm as byrnes

import tmmax
from tmmax import units
from tmmax.io import builtin, builtin_names, describe, export_material, from_file, list_materials, load_builtin, search, suggest
from tmmax.materials import Sellmeier, Tabulated, nk
from tmmax.materials.index import MaterialInfo, filter_infos
from tmmax.materials.validate import validate_table

ROOT = pathlib.Path(builtin.PACK_DIR)
INDEX = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
OLD = pathlib.Path(tmmax.nk_data_dir) / "numpy"


@pytest.mark.parametrize("name", sorted(INDEX))
def test_files_of_one_material(name):
    record, npy = INDEX[name], ROOT / "numpy" / f"{name}.npy"
    table = np.load(npy)
    assert hashlib.sha256(npy.read_bytes()).hexdigest() == record["sha256_npy"]
    csv = np.array([[float(x) for x in line.split(",")] for line in (ROOT / "csv" / f"{name}.csv").read_text().splitlines()[1:]]).T
    np.testing.assert_array_equal(csv, table)
    assert table.dtype == np.float64 and record["table_range_um"] == [table[0, 0], table[0, -1]]
    assert not [i for i in validate_table(*table, name=name) if i.severity == "error"] and (table[2] >= 0).all()
    assert record["licence"] == "CC0-1.0" and record["source"] and record["provenance"][1] == "v2026-05-24" and len(record["provenance"][6]) == 64
    assert not (OLD / f"{name}.npy").exists() and "_" in name


def test_index_is_complete():
    assert sorted(p.stem for p in (ROOT / "numpy").glob("*.npy")) == sorted(INDEX) and len(INDEX) >= 25


def test_golden_values(x64):
    n = lambda name, um: complex(nk(load_builtin(name), um * 1e-6))  # noqa: E731
    assert n("SiO2_Malitson1965", 0.5876).real == pytest.approx(1.45846, abs=5e-6)
    assert n("NBK7_Schott", 0.5875618).real == pytest.approx(1.5168, abs=5e-6)
    assert isinstance(load_builtin("SiO2_Malitson1965"), Sellmeier) and isinstance(load_builtin("Ag_Jiang2016"), Tabulated)
    # the table behind the legacy path agrees with the formula between its points
    table = np.load(ROOT / "numpy" / "SiO2_Malitson1965.npy")
    middle = (table[0, 1:] + table[0, :-1]) / 2
    exact = np.asarray(nk(load_builtin("SiO2_Malitson1965"), middle * 1e-6)).real
    np.testing.assert_allclose(np.interp(middle, table[0], table[1]), exact, atol=5e-6)


@pytest.mark.parametrize(("name", "window"), [("Ag_Jiang2016", (0.4, 0.8)), ("Au_Olmon2012_evap", (0.55, 0.8)), ("Al_McPeak2015", (0.3, 0.7))])
def test_metals_have_negative_permittivity(name, window):
    eps = np.asarray(nk(load_builtin(name), np.linspace(*window, 20) * 1e-6)) ** 2
    assert (eps.real < 0).all() and (eps.imag > 0).all()


def test_bare_silicon(precision):
    wl = np.array([400e-9, 600e-9, 800e-9])
    out = tmmax.spectrum(tmmax.make_stack([1.0, "Si_Green2008"], []), wl).R[0]
    table = np.load(ROOT / "numpy" / "Si_Green2008.npy")
    index = np.interp(wl * 1e6, table[0], table[1]) + 1j * np.interp(wl * 1e6, table[0], table[2])
    ref = [byrnes.coh_tmm("s", [1, n], [np.inf, np.inf], 0, w)["R"] for n, w in zip(index, wl)]
    np.testing.assert_allclose(out, ref, atol=precision.tol(1e-5, 1e-12))


def test_new_names_in_legacy_tmm(precision):
    from tmmax.data import load_nk_data_csv, load_nk_data_numpy
    from tmmax.tmm import tmm

    wl, th = np.linspace(450e-9, 900e-9, 7), [0.0, 0.8]
    R, T = tmm(["Air", "Ta2O5_IBAD_Gao2012", "NBK7_Schott"], [120e-9], wl, th, polarization="p")
    new = tmmax.spectrum(tmmax.make_stack(["Air", load_table("Ta2O5_IBAD_Gao2012"), load_table("NBK7_Schott")], [120e-9]), wl, th, polarization="p")
    np.testing.assert_allclose(R, new.R, atol=2e-5)
    np.testing.assert_allclose(T, new.T, atol=2e-5)
    assert load_nk_data_numpy("NBK7_Schott").shape == load_nk_data_csv("NBK7_Schott").T.shape
    with pytest.raises(FileNotFoundError):
        load_nk_data_numpy("Unobtainium_2020")


def load_table(name):
    return builtin.load_library_table(name, builtin.PACK_DIR)


@pytest.mark.parametrize("name", sorted(n for n, r in INDEX.items() if "pv" in r["tags"]))
def test_pv_materials_cover_the_visible(name):
    low, high = INDEX[name]["table_range_um"]
    assert low <= 0.41 and high >= 0.78, name
    table = np.load(ROOT / "numpy" / f"{name}.npy")
    inside = (table[0] > 0.3) & (table[0] < 1.2) & (table[2] > 1e-7)
    if inside.sum() > 2:
        assert np.abs(np.diff(np.log10(table[2][inside]))).max() < 1.0  # a smooth band edge


def test_list_and_filter():
    names = [i.name for i in list_materials(library="builtin")]
    assert names == sorted(names, key=lambda n: (n.casefold(), n)) and set(names) == set(builtin_names())
    visible = {i.name for i in list_materials(covers_wavelength_m=500e-9)}
    assert "SiO2" in visible and "Si" not in visible and not any(n.startswith("Kischkat") for n in visible)
    assert {i.name for i in list_materials(query="pv metal")} >= {"Ag_Jiang2016", "Au_Olmon2012_evap"}
    for info in list_materials(library="builtin"):
        table = np.load((OLD if (OLD / f"{info.name}.npy").exists() else ROOT / "numpy") / f"{info.name}.npy")
        assert info.wl_min_m == pytest.approx(float(table[0, 0]) * 1e-6, rel=1e-12)
        assert info.wl_max_m == pytest.approx(float(table[0, -1]) * 1e-6, rel=1e-12)
    infos = (MaterialInfo("b", "user"), MaterialInfo("A", "builtin", tags=("x",)))
    assert [i.name for i in filter_infos(infos)] == ["A", "b"] and [i.name for i in filter_infos(infos, query="X")] == ["A"]


def test_describe_and_suggest(tmp_path, monkeypatch):
    monkeypatch.setenv("TMMAX_DATA_DIR", str(tmp_path))
    text = repr(describe("SiO2"))
    assert "low-loss" in text and "0.02997 to 1.511" in text
    assert describe("Si_Green2008").temperature_K == 300 and "SiO2" in suggest("SiO")
    assert describe(load_builtin("Si_Green2008")).license == "CC0-1.0"
    assert describe(tmmax.materials.constant(1.5)).wl_min_m is None
    with pytest.raises(LookupError, match="Si_Green2008"):
        describe("Si_Green208")


def test_search(tmp_path, monkeypatch):
    monkeypatch.setenv("TMMAX_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TMMAX_OFFLINE", "1")
    from tmmax.io import rii

    rii._catalog.cache_clear()
    assert [i.name for i in search("green 2008")][0] == "Si_Green2008"  # offline: no error
    pytest.importorskip("yaml")
    monkeypatch.setenv("TMMAX_RII_PATH", str(pathlib.Path(__file__).parent / "data" / "rii"))
    found = search("green 2008")
    assert found[-1].name == "ref.info-[main, Si, Green-2008]" and found[-1].wl_min_m is None
    assert describe(found[-1].name).library == "rii"


def test_export(x64, tmp_path):
    m = load_builtin("Ag_Jiang2016")
    back = from_file(export_material(m, tmp_path / "a.csv"), unit="um")
    np.testing.assert_allclose(back.n, m.n, rtol=1e-15)
    np.testing.assert_allclose(back.wavelength_m, m.wavelength_m, rtol=1e-15)
    with np.load(export_material("Ag_Jiang2016", tmp_path / "a.npz")) as data:
        np.testing.assert_array_equal(data["k"], m.k)
        assert json.loads(str(data["meta"]))["name"] == "Ag_Jiang2016"
    wl = np.linspace(0.4e-6, 0.8e-6, 5)
    model = load_builtin("SiO2_Malitson1965")
    with np.load(export_material(model, tmp_path / "b.npz", wavelength_m=wl)) as data:
        np.testing.assert_allclose(data["n"], np.asarray(nk(model, wl)).real, rtol=1e-12)
    pytest.importorskip("yaml")
    from tmmax.io.rii import RIIKey, parse_rii_yaml

    page = parse_rii_yaml(export_material(m, tmp_path / "a.yml").read_text(), key=RIIKey("main", "Ag", "x"))
    np.testing.assert_allclose(page.k, m.k, rtol=1e-15)
    with pytest.raises(ValueError, match="wavelength_m"):
        export_material(model, tmp_path / "c.csv")
    with pytest.raises(FileExistsError):
        export_material(m, tmp_path / "a.csv")
    with pytest.raises(ValueError, match="fmt"):
        export_material(m, tmp_path / "a.txt")
    assert units.um == 1e-6


def test_every_source_is_in_database_info():
    """Run ``python tools/build_database_info.py`` after a change of the data."""
    readme = pathlib.Path(__file__).resolve().parents[1] / "database_info" / "README.md"
    if not readme.exists():
        pytest.skip("needs the repository")
    import build_database_info

    text = readme.read_text(encoding="utf-8")
    assert build_database_info.updated(text) == text
    listed = [line.strip()[4:].split("**")[0] for line in text.splitlines() if line.startswith("- **")]
    assert sorted(listed) == sorted(builtin_names())
    assert all(record["doi"] in text and record["url"] in text for record in INDEX.values())
