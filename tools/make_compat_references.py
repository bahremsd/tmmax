"""Manual generator for the frozen Byrnes ``tmm`` 0.2.0 compatibility references.

Never imported by the test suite and never run in CI.  It imports Byrnes
``tmm`` and NumPy (plus the standard library) and **never tmmax**, so every
expected value comes from an independent code.

Run from the repository root::

    python tools/make_compat_references.py

Writes ``tests/compat/data/compat_refs.json`` with full float64 precision and
provenance (tmm version, generator path, seed, date, NumPy version, git HEAD).
Complex numbers are stored as ``[re, im]``; ``d_list`` is stored as its finite
interior only, because the two half-space entries are always ``inf``.
"""

from __future__ import annotations

import datetime as _datetime
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import tmm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "compat" / "data" / "compat_refs.json"

SEED = 20261118


def _git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _complex_pairs(values):
    return [[float(np.real(z)), float(np.imag(z))] for z in values]


def _interior(d_list):
    return [float(x) for x in np.asarray(d_list, dtype=float)[1:-1]]


_NK_DIR = ROOT / "tmmax" / "nk_data" / "numpy"


def _db_nk(names, wavelength_m):
    """Database nk, mirroring tests/reference/registry.case_nk (NumPy only)."""
    values = []
    for name in names:
        table = np.load(_NK_DIR / f"{name}.npy")
        xp = table[0] * 1e-6  # micrometres -> metres, as tmmax.data does
        n = np.interp(wavelength_m, xp, table[1])
        k = np.interp(wavelength_m, xp, table[2])
        values.append(complex(float(n), float(k)))
    return values


def _coh(pol, n_list, interior, th_0, lam_vac):
    d_list = [np.inf, *interior, np.inf]
    data = tmm.coh_tmm(pol, list(n_list), d_list, th_0, lam_vac)
    return {
        "kind": "coh",
        "pol": pol,
        "n_list": _complex_pairs(n_list),
        "d_list": [float(x) for x in interior],
        "th_0": float(th_0),
        "lam_vac": float(lam_vac),
        "R": float(data["R"]),
        "T": float(data["T"]),
    }


def _reverse(pol, n_list, interior, th_0, lam_vac):
    d_list = [np.inf, *interior, np.inf]
    data = tmm.coh_tmm_reverse(pol, list(n_list), d_list, th_0, lam_vac)
    spec = _coh(pol, n_list, interior, th_0, lam_vac)
    spec.update(
        {
            "kind": "reverse",
            "R": float(data["R"]),
            "T": float(data["T"]),
            "echo_n_list": _complex_pairs(data["n_list"]),
            "echo_d_list": _interior(data["d_list"]),
            "echo_th_0": float(np.real(data["th_0"])),
            "echo_lam_vac": float(data["lam_vac"]),
        }
    )
    return spec


def _inc(pol, n_list, interior, c_list, th_0, lam_vac):
    d_list = [np.inf, *interior, np.inf]
    data = tmm.inc_tmm(pol, list(n_list), d_list, list(c_list), th_0, lam_vac)
    return {
        "kind": "inc",
        "pol": pol,
        "n_list": _complex_pairs(n_list),
        "d_list": [float(x) for x in interior],
        "c_list": list(c_list),
        "th_0": float(th_0),
        "lam_vac": float(lam_vac),
        "R": float(data["R"]),
        "T": float(data["T"]),
    }


def _unpol(n_list, interior, th_0, lam_vac):
    d_list = [np.inf, *interior, np.inf]
    data = tmm.unpolarized_RT(list(n_list), d_list, th_0, lam_vac)
    return {
        "kind": "unpol",
        "n_list": _complex_pairs(n_list),
        "d_list": [float(x) for x in interior],
        "th_0": float(th_0),
        "lam_vac": float(lam_vac),
        "R": float(data["R"]),
        "T": float(data["T"]),
    }


def _random_stacks():
    rng = np.random.default_rng(SEED)
    cases = {}
    for index in range(200):
        n_layers = int(rng.integers(1, 11))
        n_re = rng.uniform(1.2, 3.5, n_layers)
        # Most layers are nearly lossless so Byrnes T stays well above the
        # float32 1e-5 floor.  60% of stacks get one clearly lossy interior
        # layer (k in [0.10, 0.12]) so absorption is still exercised.
        n_im = rng.uniform(0.0, 0.005, n_layers)
        if rng.random() < 0.6:
            n_im[int(rng.integers(0, n_layers))] = rng.uniform(0.10, 0.12)
        n_list = [1.0 + 0j] + [complex(n_re[i], n_im[i]) for i in range(n_layers)] + [complex(rng.uniform(1.3, 2.0), rng.uniform(0.0, 0.3))]
        interior = [float(x) for x in rng.uniform(20.0, 800.0, n_layers)]
        th_0 = float(rng.uniform(0.0, 69.0)) * math.pi / 180.0
        lam_vac = float(rng.uniform(300.0, 900.0))
        for pol in ("s", "p"):
            cases[f"random_{index:03d}_{pol}"] = _coh(pol, n_list, interior, th_0, lam_vac)
    return cases


def _examples():
    cases = {}
    # sample1: thin non-absorbing layer over a thick absorbing layer.
    n1 = [1.0, 2.2, 3.3 + 0.3j, 1.0]
    interior1 = [100.0, 300.0]
    for k in (0.0001, 0.00505, 0.01):
        lam = 1.0 / k
        cases[f"sample1_Rnorm_{k:.5f}"] = _coh("s", n1, interior1, 0.0, lam)
        cases[f"sample1_R45_{k:.5f}"] = _unpol(n1, interior1, 45.0 * math.pi / 180.0, lam)

    # sample2: one film with tabulated, wavelength-dependent index (knots).
    knots = [
        (200.0, 2.1 + 0.1j),
        (300.0, 2.4 + 0.3j),
        (400.0, 2.3 + 0.4j),
        (500.0, 2.2 + 0.4j),
        (750.0, 2.2 + 0.5j),
    ]
    for lam, n_film in knots:
        cases[f"sample2_{lam:g}"] = _coh("s", [1.0, n_film, 1.0], [300.0], 0.0, lam)

    # sample3: ellipsometric stack, R/T at three points of the thickness sweep.
    n3 = [1.0, 1.46, 3.87 + 0.02j]
    for d in (252.5, 505.0, 757.6):
        for pol in ("s", "p"):
            cases[f"sample3_{d:g}_{pol}"] = _coh(pol, n3, [d], 70.0 * math.pi / 180.0, 633.0)

    # sample4: same stack as position_resolved_test, p polarization.
    cases["sample4_p"] = _coh("p", [1.0, 2.2 + 0.2j, 3.3 + 0.3j, 1.0], [100.0, 300.0], math.pi / 4.0, 400.0)

    # sample5: air / 300 nm SiO2 / Si, normal incidence, Si data knots.
    si = [
        (400.0, 5.57 + 0.387j),
        (450.0, 4.67 + 0.145j),
        (500.0, 4.30 + 0.0728j),
        (550.0, 4.08 + 0.0406j),
        (600.0, 3.95 + 0.0257j),
        (650.0, 3.85 + 0.0164j),
        (700.0, 3.78 + 0.0126j),
    ]
    for lam, n_si in si:
        cases[f"sample5_{lam:g}"] = _coh("s", [1.0, 1.46, n_si], [300.0], 0.0, lam)

    # sample6: full SPR angle sweep (300 points, 30-60 deg, p).
    n6 = [1.517, 3.719 + 4.362j, 0.130 + 3.162j, 1.0]
    for i, th in enumerate(np.linspace(30.0, 60.0, 300)):
        cases[f"sample6_{i:03d}"] = _coh("p", n6, [5.0, 30.0], float(th) * math.pi / 180.0, 633.0)
    return cases


def _reverse_cases(stacks):
    cases = {}
    for index, (n_list, interior, th_0, lam_vac) in enumerate(stacks):
        for pol in ("s", "p"):
            cases[f"reverse_{index:02d}_{pol}"] = _reverse(pol, n_list, interior, th_0, lam_vac)
    return cases


def _unpolarized_cases(stacks):
    cases = {}
    for index, (n_list, interior, th_0, lam_vac) in enumerate(stacks):
        cases[f"unpol_{index:02d}"] = _unpol(n_list, interior, th_0, lam_vac)
    return cases


def _rt_interface(pol):
    """RT_test stack: a single interface, stored through coh_tmm and interface_*."""
    n_i, n_f = 2.0, 3.0 + 0.2j
    th_i = math.pi / 5.0
    th_f = tmm.tmm_core.snell(n_i, n_f, th_i)
    spec = _coh(pol, [n_i, n_f], [], th_i, 100.0)
    spec["interface_R"] = float(tmm.tmm_core.interface_R(pol, n_i, n_f, th_i, th_f))
    spec["interface_T"] = float(tmm.tmm_core.interface_T(pol, n_i, n_f, th_i, th_f))
    return spec


def main():
    th_reverse = 0.3
    reverse_stacks = [
        (
            [1.0, 2.2 + 0.1j, 1.5],
            [200.0],
            th_reverse,
            550.0,
        ),
        ([1.0, 1.7 + 0.05j, 1.4], [80.0], 0.1, 700.0),
        ([1.0, 2.0, 1.6], [120.0], 0.5, 500.0),
    ]
    unpol_stacks = [
        ([1.0, 2.2, 3.3 + 0.3j, 1.0], [100.0, 300.0], 0.0, 600.0),
        ([1.0, 2.2 + 0.1j, 1.5, 1.0], [200.0, 120.0], 0.4, 550.0),
        ([1.0, 1.46, 3.87 + 0.02j], [300.0], 45.0 * math.pi / 180.0, 633.0),
    ]

    coherent_ported = {
        "basic_s": _coh("s", [1, 2 + 4j, 3 + 0.3j, 1 + 0.1j], [2, 3], 0.1, 100),
        "basic_p": _coh("p", [1, 2 + 4j, 3 + 0.3j, 1 + 0.1j], [2, 3], 0.1, 100),
        "rt_s": _rt_interface("s"),
        "rt_p": _rt_interface("p"),
        "coh_overflow_s": _coh("s", [1.0, 2 + 0.1j, 1 + 3j, 4.0, 5.0], [50.0, 1e5, 50.0], 0.0, 200.0),
    }

    incoherent_ported = {
        # Byrnes tests.py incoherent_test, first (real-n0) case.
        "incoherent_case1_s": _inc("s", [1.0, 2.0, 3.0], [567.0], ["i", "i", "i"], math.pi / 3.0, 400.0),
        "incoherent_case1_p": _inc("p", [1.0, 2.0, 3.0], [567.0], ["i", "i", "i"], math.pi / 3.0, 400.0),
        "incoherent_lossless_s": _inc("s", [1.0, 1.5, 1.0], [1e-3], ["i", "i", "i"], 0.0, 550e-9),
        # Layouts "01" and "10" from tests/reference/cases_core.py (real n0).
        "layout_01_s": _inc(
            "s",
            [1.0, 1.5, 1.5 + 0.001j, 1.0],
            [1e-6, 10e-6],
            ["i", "c", "i", "i"],
            0.0,
            550e-9,
        ),
        "layout_10_s": _inc(
            "s",
            [1.0, 1.5 + 0.001j, 1.5, 1.0],
            [10e-6, 1e-6],
            ["i", "i", "c", "i"],
            0.0,
            550e-9,
        ),
        "inc_overflow_s": _inc(
            "s",
            [1.0, 2.0, 1 + 3j, 4.0, 5.0],
            [50.0, 1e5, 50.0],
            ["i", "i", "i", "i", "i"],
            0.0,
            200.0,
        ),
    }
    # Byrnes tests.py incoherent_test, last block (L337-357): n0 = 1+0.0j is
    # real, so this case is R/T-computable in phase 1 (the Byrnes test itself
    # compares absorption, which is phase 2).
    for pol in ("s", "p"):
        for lam in (40.0, 45.0, 50.0):
            spec = _inc(
                pol,
                [1 + 0.0j, 2 + 0.0002j, 3 + 0.0001j, 3 + 0.4j],
                [10000.0, 10200.0],
                ["i", "i", "i", "i"],
                math.pi / 3.0,
                lam,
            )
            # Byrnes snell returns complex128 even for real incidence.
            spec["th_0_complex"] = True
            incoherent_ported[f"incoherent_case5_{lam:g}_{pol}"] = spec

    # All-coherent interior: compare inc_tmm with coh_tmm and with Byrnes.
    inc_allcoherent = {
        "allcoherent_s": _inc(
            "s",
            [1, 2 + 4j, 3 + 0.3j, 1 + 0.1j],
            [2.0, 3.0],
            ["i", "c", "c", "i"],
            0.1,
            100.0,
        ),
        "allcoherent_p": _inc(
            "p",
            [1, 2 + 4j, 3 + 0.3j, 1 + 0.1j],
            [2.0, 3.0],
            ["i", "c", "c", "i"],
            0.1,
            100.0,
        ),
    }

    # Units: the same physical stack in nm, um and m (numbers stored in nm).
    units = {
        "units_s": _coh("s", [1.0, 2.2 + 0.1j, 1.5], [200.0], 0.3, 550.0),
        "units_p": _coh("p", [1.0, 2.2 + 0.1j, 1.5], [200.0], 0.3, 550.0),
    }

    # TIR exit medium, real case: tests/reference/cases_core.py tir_grid_tio2_s/p
    # (TiO2 | SiO2 200 nm | Air, 500/550/600 nm, 0-89 deg).  nk is built exactly
    # as tests/reference/registry.case_nk: load tmmax/nk_data/numpy/*.npy and
    # linearly interpolate at the wavelength (float64), without importing tmmax.
    # At 600 nm, 30 deg, s this is the guide's known-bug case (R 0.99304 ->
    # 0.95897).
    tir = {}
    for pol in ("s", "p"):
        for wl_nm in (500.0, 550.0, 600.0):
            n_list = _db_nk(["TiO2", "SiO2", "Air"], wl_nm * 1e-9)
            for angle_deg in (0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 89):
                tir[f"tio2_{wl_nm:g}_{angle_deg:02d}_{pol}"] = _coh(pol, n_list, [200e-9], math.radians(angle_deg), wl_nm * 1e-9)

    # Synthetic TIR control (NOT from cases_core.py): glass 1.5 | glass 1.5,
    # 100 nm | air 1.0, 550 nm, 60 deg.
    tir["synthetic_tir_s"] = _coh("s", [1.5, 1.5, 1.0], [100e-9], math.radians(60.0), 550e-9)
    tir["synthetic_tir_p"] = _coh("p", [1.5, 1.5, 1.0], [100e-9], math.radians(60.0), 550e-9)

    # Incoherent off-by-one: tests/reference/cases_core.py incoh_absorbing
    # (air 1.0 | abs 1.5 + 0.001i, 10 um | air 1.0, 550 nm, 0 rad).
    off_by_one = {
        "off_by_one_s": _inc(
            "s",
            [1.0, 1.5 + 0.001j, 1.0],
            [10e-6],
            ["i", "i", "i"],
            0.0,
            550e-9,
        ),
        "off_by_one_p": _inc(
            "p",
            [1.0, 1.5 + 0.001j, 1.0],
            [10e-6],
            ["i", "i", "i"],
            0.0,
            550e-9,
        ),
    }

    payload = {
        "provenance": {
            "code": "tmm 0.2.0",
            "dtype": "float64",
            "generator": "tools/make_compat_references.py",
            "seed": SEED,
            "created": _datetime.date.today().isoformat(),
            "numpy": np.__version__,
            "git_head": _git_head(),
            "tir_source": (
                "tests/reference/cases_core.py tir_grid_tio2_s/p"
                " (TiO2|SiO2 200 nm|Air, 500/550/600 nm, 0-89 deg); nk built as"
                " tests/reference/registry.case_nk: NumPy linear interpolation of"
                " tmmax/nk_data/numpy/*.npy at the wavelength, float64;"
                " synthetic_tir_* is a synthetic control not from cases_core.py"
            ),
            "off_by_one_source": "tests/reference/cases_core.py incoh_absorbing",
        },
        "groups": {
            "random": _random_stacks(),
            "examples": _examples(),
            "reverse": _reverse_cases(reverse_stacks),
            "unpolarized": _unpolarized_cases(unpol_stacks),
            "coherent_ported": coherent_ported,
            "incoherent_ported": incoherent_ported,
            "inc_allcoherent": inc_allcoherent,
            "units": units,
            "tir": tir,
            "off_by_one": off_by_one,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(len(group) for group in payload["groups"].values())
    print(f"wrote {OUT} ({total} cases)")


if __name__ == "__main__":
    raise SystemExit(main())
