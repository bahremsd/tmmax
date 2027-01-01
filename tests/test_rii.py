"""refractiveindex.info reader (MAT-09): names, formulas, pages, cache. No network."""

import pathlib
import shutil

import numpy as np
import pytest

import tmmax
from tmmax.io import RIIKey, RIIOfflineError, load_material, load_rii, rii, rii_catalog
from tmmax.materials import Cauchy, Sellmeier, Tabulated, nk
from tmmax.materials.rii_formulas import rii_formula_n

yaml = pytest.importorskip("yaml")
LOCAL = pathlib.Path(__file__).parent / "data" / "rii"
KEY = RIIKey("main", "X", "Y")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty cache and a fake network that serves the fixture pages and counts the requests."""
    monkeypatch.setenv("TMMAX_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("TMMAX_RII_PATH", raising=False)
    monkeypatch.delenv("TMMAX_OFFLINE", raising=False)
    rii._catalog.cache_clear()
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        path = rii.urllib.parse.unquote(request.full_url.split("/database/", 1)[1])
        return open(LOCAL / "database" / path, "rb")

    monkeypatch.setattr(rii.urllib.request, "urlopen", urlopen)
    yield calls
    rii._catalog.cache_clear()


@pytest.mark.parametrize(
    ("name", "parts"),
    [
        ("ref.info-[main, SiO2, Malitson]", ("main", "SiO2", "Malitson")),
        ("ref.info-[main,Si,Green-2008]", ("main", "Si", "Green-2008")),
        ("ref.info-[ main ,  Si , Vuye-20C ]", ("main", "Si", "Vuye-20C")),
        ("ref.info-['main', 'Si', \"Green-2008\"]", ("main", "Si", "Green-2008")),
        ("ref.info-[main, SiO2, Müller (film, α)]", ("main", "SiO2", "Müller (film, α)")),
    ],
)
def test_names(name, parts):
    assert rii.parse_rii_name(name) == (*parts, rii.DEFAULT_RII_TAG)


def test_bad_names():
    assert rii.parse_rii_name("SiO2") is None
    for name in ("ref.info-[main, SiO2]", "ref.info-main, SiO2, Malitson", "ref.info-[main, SiO2, Malitson", "ref.info-[,,]"):
        with pytest.raises(ValueError, match="malformed"):
            rii.parse_rii_name(name)


def oracle(formula, c, x):
    """Plain transcription of the official formula sheet."""
    c = [*c, *[0.0] * (18 - len(c))]
    if formula == 1:
        return np.sqrt(1 + c[0] + sum(c[i] * x**2 / (x**2 - c[i + 1] ** 2) for i in range(1, 17, 2) if c[i]))
    if formula == 2:
        return np.sqrt(1 + c[0] + sum(c[i] * x**2 / (x**2 - c[i + 1]) for i in range(1, 17, 2) if c[i]))
    if formula in (3, 5):
        y = c[0] + sum(c[i] * x ** c[i + 1] for i in range(1, 17, 2) if c[i])
        return np.sqrt(y) if formula == 3 else y
    if formula == 4:
        y = c[0] + c[1] * x ** c[2] / (x**2 - c[3] ** c[4]) + (c[5] * x ** c[6] / (x**2 - c[7] ** c[8]) if c[5] else 0)
        return np.sqrt(y + sum(c[i] * x ** c[i + 1] for i in range(9, 17, 2) if c[i]))
    if formula == 6:
        return 1 + c[0] + sum(c[i] / (c[i + 1] - x**-2) for i in range(1, 11, 2) if c[i])
    if formula == 7:
        return c[0] + c[1] / (x**2 - 0.028) + c[2] / (x**2 - 0.028) ** 2 + c[3] * x**2 + c[4] * x**4 + c[5] * x**6
    if formula == 8:
        y = c[0] + c[1] * x**2 / (x**2 - c[2]) + c[3] * x**2
        return np.sqrt((1 + 2 * y) / (1 - y))
    return np.sqrt(c[0] + c[1] / (x**2 - c[2]) + c[3] * (x - c[4]) / ((x - c[4]) ** 2 + c[5]))


@pytest.mark.parametrize(
    ("formula", "c"),
    [
        (1, [0, 0.69, 0.068, 0.41, 0.116, 0.9, 9.9]),
        (2, [0.1, 1.04, 0.006, 0.23, 0.02]),
        (3, [2.2, 0.01, 2, 0.02, -2, -1e-3, -4]),
        (4, [2.1, 0.9, 0, 0.12, 2, 1.1, 2, 9.0, 2, 1e-3, 2]),
        (4, [2.1, 0.9, 0, 0.12, 2]),
        (5, [1.5, -0.003, 2, 0.004, -2]),
        (6, [0, 0.058, 238.0, 0.0017, 57.4]),
        (7, [3.4, 0.14, -0.02, -2e-7, 1e-9, 0]),
        (8, [0.25, 0.2, 0.02, -1e-3]),
        (9, [2.4, 0.01, 0.02, 0.05, 0.1, 0.3]),
    ],
)
def test_formulas(x64, formula, c):
    x = np.linspace(0.4, 2.0, 9)
    np.testing.assert_allclose(rii_formula_n(formula, np.array(c, float), x), oracle(formula, c, x), rtol=1e-12)


def test_unknown_formula():
    with pytest.raises(ValueError, match="1 to 9"):
        rii_formula_n(10, [1.0], 1.0)


def test_pages(x64):
    malitson = load_rii("main", "SiO2", "Malitson", path=LOCAL)
    assert isinstance(malitson, Sellmeier) and malitson.meta.temperature_K == 293 and "k_missing" in malitson.meta.flags
    assert complex(nk(malitson, 0.5876e-6)).real == pytest.approx(1.45846, abs=5e-6)
    assert malitson.meta.doi == "https://doi.org/10.1364/JOSA.55.001205" and malitson.meta.provenance[1] == rii.DEFAULT_RII_TAG
    bk7 = load_rii("specs", "SCHOTT-optical", "N-BK7", path=LOCAL)
    assert isinstance(bk7, Tabulated) and "sampled_from_formula" in bk7.meta.flags
    d_line = complex(nk(bk7, 0.5875618e-6))
    assert d_line.real == pytest.approx(1.5168, abs=5e-6) and 0 < d_line.imag < 1e-7
    glass = load_rii("glass", "soda-lime", "Rubin-clear", path=LOCAL)
    um = 0.6
    assert complex(nk(glass, um * 1e-6)).real == pytest.approx(1.5130 - 0.003169 * um**2 + 0.003962 / um**2, abs=1e-6)
    assert glass.meta.wl_min_m == pytest.approx(0.31e-6) and "k_missing" not in glass.meta.flags
    silicon = load_rii("main", "Si", "Green-2008", path=LOCAL)
    assert silicon.meta.flags == () and silicon.meta.temperature_K == 300
    assert "uniaxial_half" in load_rii("main", "Al2O3", "Malitson-o", path=LOCAL).meta.flags


def page(*blocks, extra=""):
    return "DATA:\n" + "".join(blocks) + extra


TABLE_N = "  - type: tabulated n\n    data: |\n        0.5 1.5\n        1.0 1.4\n"
TABLE_K = "  - type: tabulated k\n    data: |\n        0.8 0.1\n        2.0 0.3\n"


def test_page_rules(x64):
    both = rii.parse_rii_yaml(page(TABLE_N, TABLE_K), key=KEY)
    np.testing.assert_allclose(both.wavelength_m, [0.8e-6, 1.0e-6])  # the common range
    np.testing.assert_allclose(both.n, [1.44, 1.4])
    cauchy = rii.parse_rii_yaml(page("  - type: formula 5\n    wavelength_range: 0.4 1\n    coefficients: 1.4 0.003 -2 1e-05 -4\n"), key=KEY)
    assert isinstance(cauchy, Cauchy) and float(cauchy.c_um4) == 1e-5  # YAML reads 1e-05 as a string
    with pytest.raises(ValueError, match="ambiguous"):
        rii.parse_rii_yaml(page(TABLE_N, TABLE_N), key=KEY)
    with pytest.raises(ValueError, match="unknown data block"):
        rii.parse_rii_yaml(page("  - type: magic\n"), key=KEY)
    with pytest.raises(ValueError, match="2025 or newer"):
        rii.parse_rii_yaml("OLD: 1\n", key=KEY)
    with pytest.raises(ValueError, match="overlap"):
        rii.parse_rii_yaml(page(TABLE_N, TABLE_K.replace("0.8", "1.5")), key=KEY)


def test_cache(cache, tmp_path, monkeypatch):
    first = load_material("ref.info-[main, SiO2, Malitson]")
    assert len(cache) == 2 and rii.DEFAULT_RII_TAG in cache[0]
    monkeypatch.setenv("TMMAX_OFFLINE", "1")
    rii._catalog.cache_clear()
    assert load_rii("main", "SiO2", "Malitson").meta == first.meta and len(cache) == 2
    with pytest.raises(RIIOfflineError, match="python -m tmmax.io.rii fetch"):
        load_rii("main", "Si", "Green-2008")
    stored = next((tmp_path / "cache").rglob("Malitson.yml"))
    stored.write_text(stored.read_text() + "#")
    with pytest.raises(ValueError, match="damaged"):
        load_rii("main", "SiO2", "Malitson")


def test_not_found(cache):
    with pytest.raises(LookupError, match="Malitson"):
        load_rii("main", "SiO2", "Maliton")
    with pytest.raises(LookupError, match="no book 'SiO3'"):
        load_rii("main", "SiO3", "Malitson")
    with pytest.raises(ValueError, match="not a refractiveindex"):
        load_rii("SiO2")
    assert len({e.data_path for e in rii_catalog()}) == 5


def test_in_a_stack_and_in_legacy_tmm(cache):
    from tmmax.tmm import tmm

    name, wl = "ref.info-[main, Si, Green-2008]", np.array([400e-9, 600e-9, 800e-9])
    new = tmmax.spectrum(tmmax.make_stack(["Air", name], []), wl)
    packed = tmmax.spectrum(tmmax.make_stack(["Air", "Si_Green2008"], []), wl)
    np.testing.assert_allclose(new.R, packed.R, atol=1e-6)
    R, _ = tmm(["Air", name, "SiO2"], [1e-7], wl, [0.0])
    R2, _ = tmm(["Air", "Si_Green2008", "SiO2"], [1e-7], wl, [0.0])
    np.testing.assert_allclose(R, R2, atol=1e-6)
    R, _ = tmm(["Air", "ref.info-[main, SiO2, Malitson]", "SiO2"], [1e-7], wl, [0.0])
    assert np.isfinite(R).all()


def test_missing_extra(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "yaml", None)
    with pytest.raises(ImportError, match=r"tmmax\[rii\]"):
        rii.parse_rii_yaml("", key=KEY)


def test_command_line(cache, capsys):
    assert rii._main(["search", "bk7"]) == 0 and "[specs, SCHOTT-optical, N-BK7]" in capsys.readouterr().out
    assert rii._main(["fetch", "ref.info-[main, Si, Green-2008]"]) == 0


@pytest.mark.network
def test_real_catalogue(tmp_path, monkeypatch):
    monkeypatch.setenv("TMMAX_CACHE_DIR", str(tmp_path))
    rii._catalog.cache_clear()
    assert len(rii_catalog()) > 2000
    assert isinstance(load_rii("main", "SiO2", "Malitson"), Sellmeier)
    shutil.rmtree(tmp_path / "rii")
