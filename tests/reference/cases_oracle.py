"""TEST-05 oracle reference cases (importable by tests, no generator dependency).

This module only defines the frozen case set and small pure-NumPy helpers. It
imports neither ``reference.generate`` (the dev-only generator) nor PyMoosh nor
mpmath, so tests, the accuracy plots and the generator all share one case list
(guide section 8: the generator is not a test dependency).

The inputs are rounded through float32 once (``_f32``) and then stored as
float64 copies, so every code sees the same numbers despite tmmax building its
``nk``/wavelengths in float32.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NK_DIR = ROOT / "tmmax" / "nk_data" / "numpy"

from reference.registry import RefCase, StackSpec  # noqa: E402

DEG = math.pi / 180.0
LAM = 550e-9

#: Database quarter-wave thicknesses at 550 nm.
QW_TIO2 = 57.2e-9
QW_SIO2 = 94.2e-9

#: Constant media for the analytic / TIR / FTIR / incoherent cases.
CONSTANTS = {
    "air": 1.0 + 0.0j,
    "glass": 1.5 + 0.0j,
    "H": 2.3 + 0.0j,
    "abs": 1.5 + 0.00527j,
    "absA": 1.5 + 0.00527j,
    "absB": 1.5 + 0.00156j,
}

SEED = 20261114
RANDOM_LOW_NM = 30.0
RANDOM_HIGH_NM = 200.0
JITTER = 0.05

#: Ge 50 um wavelengths, split objectively by the single-pass transmission.
GE50_THICKNESS_M = 50e-6
GE50_ANGLES_DEG = (0, 30)
GE50_WAVELENGTHS_NM = (405, 800, 1200, 1500, 1800, 2000, 2500, 3000)
TRANSPARENT_THRESHOLD = 1e-3


def db_range(name):
    """Return ``(min_um, max_um)`` of a database material table."""
    table = np.load(NK_DIR / f"{name}.npy", allow_pickle=False)
    return float(table[0].min()), float(table[0].max())


def _f32(value):
    """Round a float through float32 (the value every code then sees)."""
    return float(np.float32(value))


def _f32_complex(value):
    value = complex(value)
    return complex(np.float32(value.real), np.float32(value.imag))


def _m(nm):
    return _f32(nm * 1e-9)


def _deg(angle):
    return _f32(angle * DEG)


def _real(names, thickness):
    return StackSpec(tuple(names), tuple(_f32(t) for t in thickness), None, None)


def _const(names, thickness, incoherent=None):
    used = {}
    for name in names:
        used[name] = _f32_complex(CONSTANTS[name])
    return StackSpec(
        tuple(names),
        tuple(_f32(t) for t in thickness),
        None if incoherent is None else tuple(bool(x) for x in incoherent),
        tuple(used.items()),
    )


def _case(case_id, stack, wavelengths_m, angles_rad, polarization, bug=None):
    return RefCase(
        id=case_id,
        kind="cross_code",
        stack=stack,
        wavelengths_m=tuple(_f32(w) for w in wavelengths_m),
        angles_rad=tuple(_f32(a) for a in angles_rad),
        polarization=polarization,
        n_layers=len(stack.thickness_m),
        bug=bug,
    )


def qw_names_thickness(n_layers, kind="qw"):
    """Alternating TiO2/SiO2 mirror with exactly ``n_layers`` finite layers.

    ``kind="qw"`` uses the exact quarter-wave thicknesses; ``kind="random"``
    adds a deterministic +-5 % thickness jitter (seeded, still a quarter-wave
    mirror so the pass band stays where the tests can see it).
    """
    rng = np.random.default_rng(SEED)
    names = ["Air"]
    thickness = []
    for index in range(n_layers):
        base = QW_TIO2 if index % 2 == 0 else QW_SIO2
        value = base if kind == "qw" else base * (1.0 + rng.uniform(-JITTER, JITTER))
        names.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(value)
    names.append("Air")
    return names, thickness


def random_names_thickness(n_layers, seed):
    """Alternating TiO2/SiO2 with seeded random thicknesses (30-200 nm)."""
    rng = np.random.default_rng(seed)
    names = ["Air"]
    thickness = []
    for index in range(n_layers):
        names.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(float(rng.uniform(RANDOM_LOW_NM, RANDOM_HIGH_NM)) * 1e-9)
    names.append("Air")
    return names, thickness


def ge50_single_pass(wavelength_nm, angle_deg):
    """Single-pass intensity factor ``exp(-2 Im(phi))`` of the 50 um Ge slab.

    Computed from the database table and the case inputs (thickness, angle,
    wavelength) in pure NumPy, independent of tmmax/JAX.
    """
    table = np.load(NK_DIR / "Ge.npy", allow_pickle=False)
    wl_um = wavelength_nm / 1000.0
    n = np.interp(wl_um, table[0], table[1])
    k = np.interp(wl_um, table[0], table[2])
    nk = n + 1j * k
    xi = np.sin(np.radians(angle_deg))
    q = np.sqrt(nk**2 - xi**2)
    q = np.where(q.imag < 0.0, -q, q)
    phi = 2.0 * np.pi * q * GE50_THICKNESS_M / (wavelength_nm * 1e-9)
    return float(np.exp(-2.0 * phi.imag))


def ge50_split():
    """Return ``(transparent_nm, absorbing_nm)`` by the single-pass rule.

    A wavelength is transparent when its worst-angle single-pass factor is
    ``>= 1e-3``; the rest (opaque, tiny T, float32 phase trap) are absorbing.
    """
    transparent, absorbing = [], []
    for wl in GE50_WAVELENGTHS_NM:
        if min(ge50_single_pass(wl, a) for a in GE50_ANGLES_DEG) >= TRANSPARENT_THRESHOLD:
            transparent.append(wl)
        else:
            absorbing.append(wl)
    return tuple(transparent), tuple(absorbing)


def _registry_by_id(case_id):
    """Return the TEST-04 ``REGISTRY`` entry ``case_id`` (or ``None``)."""
    from reference import cases_core  # noqa: F401  (populates REGISTRY)
    from reference.registry import REGISTRY

    return REGISTRY.get(case_id)


def _define():
    cases = []

    for layers, wl, angles in (
        (1, (500, 550, 600, 650, 700), (0, 30, 60, 85)),
        (6, (500, 550, 600, 650, 700), (0, 30, 60, 85)),
        (20, (500, 550, 600, 650, 700), (0, 30, 60, 85)),
        (200, (500, 550, 700), (0, 30, 60)),
    ):
        names, thickness = qw_names_thickness(layers, "qw")
        for pol in ("s", "p"):
            cases.append(
                _case(
                    f"oracle_qw_n{layers}_{pol}",
                    _real(names, thickness),
                    [_m(w) for w in wl],
                    [_deg(a) for a in angles],
                    pol,
                )
            )
    names, thickness = qw_names_thickness(1000, "qw")
    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_qw_n1000_{pol}",
                _real(names, thickness),
                [_m(w) for w in (400, 500, 550, 700, 750, 800)],
                [_deg(0), _deg(45)],
                pol,
            )
        )

    for layers, wl, angles in (
        (1, (500, 550, 600, 650, 700), (0, 30, 60, 85)),
        (6, (500, 550, 600, 650, 700), (0, 30, 60, 85)),
        (20, (500, 550, 600, 650, 700), (0, 30, 60, 85)),
        (200, (500, 550, 700), (0, 30, 60)),
    ):
        names, thickness = random_names_thickness(layers, SEED + layers)
        for pol in ("s", "p"):
            cases.append(
                _case(
                    f"oracle_rand_n{layers}_{pol}",
                    _real(names, thickness),
                    [_m(w) for w in wl],
                    [_deg(a) for a in angles],
                    pol,
                )
            )
    names, thickness = qw_names_thickness(1000, "random")
    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_rand_n1000_{pol}",
                _real(names, thickness),
                [_m(w) for w in (400, 500, 550, 700, 750, 800)],
                [_deg(0), _deg(45)],
                pol,
            )
        )

    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_ge_{pol}",
                _real(["Air", "Ge", "SiO2"], [100e-9]),
                [_m(w) for w in (450, 550, 700, 900)],
                [_deg(a) for a in (0, 30, 60)],
                pol,
            )
        )
        cases.append(
            _case(
                f"oracle_ito_{pol}",
                _real(["Air", "ITO", "SiO2"], [150e-9]),
                [_m(w) for w in (450, 550, 650)],
                [_deg(a) for a in (0, 30, 60)],
                pol,
            )
        )

    # Ge 50 um split by single-pass transmission: absorbing (opaque, tiny T)
    # and transparent (thick-layer float32 phase trap, known bug).
    transparent_nm, absorbing_nm = ge50_split()
    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_ge50_{pol}",
                _real(["Air", "Ge", "Air"], [GE50_THICKNESS_M]),
                [_m(w) for w in absorbing_nm],
                [_deg(a) for a in GE50_ANGLES_DEG],
                pol,
            )
        )
        cases.append(
            _case(
                f"oracle_ge50_ir_{pol}",
                _real(["Air", "Ge", "Air"], [GE50_THICKNESS_M]),
                [_m(w) for w in transparent_nm],
                [_deg(a) for a in GE50_ANGLES_DEG],
                pol,
                bug="thick_layer_f32_phase",
            )
        )

    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_tir_{pol}",
                _const(["glass", "H", "air"], [200e-9]),
                [_m(550)],
                [_deg(a) for a in (40, 45, 50, 60, 70, 80, 89.9)],
                pol,
            )
        )

    for gap_um in (0.2, 1.0, 5.0):
        label = str(gap_um).replace(".", "p")
        for pol in ("s", "p"):
            cases.append(
                _case(
                    f"oracle_ftir_{label}_{pol}",
                    _const(["glass", "air", "glass"], [gap_um * 1e-6]),
                    [_m(550)],
                    [_deg(a) for a in (45, 55, 65, 75)],
                    pol,
                )
            )

    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_incoh_mixed_{pol}",
                _const(
                    ["air", "glass", "abs", "glass", "air"],
                    [1e-6, 10e-6, 1e-6],
                    [False, True, False],
                ),
                [_m(550), _m(650)],
                [_deg(a) for a in (0, 30, 60)],
                pol,
            )
        )
        cases.append(
            _case(
                f"oracle_incoh_double_{pol}",
                _const(
                    ["air", "absA", "glass", "absB", "air"],
                    [10e-6, 1e-6, 10e-6],
                    [True, False, True],
                ),
                [_m(550)],
                [_deg(a) for a in (0, 60)],
                pol,
            )
        )

    quick_names = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
    quick_thickness = [630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9]
    for pol in ("s", "p"):
        cases.append(
            _case(
                f"oracle_angle_{pol}",
                _real(quick_names, quick_thickness),
                [_m(w) for w in (500, 550, 600, 700)],
                [_deg(a) for a in (0, 15, 30, 45, 60, 75, 89.9)],
                pol,
            )
        )

    for registry_id, case_id, pol, bug in (
        ("grazing_near", "oracle_grazing_near_s", "s", "grazing_near_precision"),
        ("grazing_near", "oracle_grazing_near_p", "p", "grazing_near_precision"),
        ("scalar_pol", "oracle_scalar_pol_s", "s", "scalar_pol_nan"),
    ):
        source = _registry_by_id(registry_id)
        if source is None:
            print(f"no REGISTRY entry {registry_id!r}; {case_id} left out")
            continue
        cases.append(source._replace(id=case_id, kind="cross_code", polarization=pol, bug=bug))
    return tuple(cases)


ORACLE_CASES = _define()
CASES_BY_ID = {case.id: case for case in ORACLE_CASES}

#: Family keys and descriptions, longest id prefix first for exact matching.
_FAMILIES = (
    ("oracle_incoh_mixed", "mixed coherent/incoherent absorbing stack"),
    ("oracle_incoh_double", "two absorbing incoherent layers"),
    ("oracle_grazing_near", "near-grazing known-bug inputs (grazing_near_precision)"),
    ("oracle_scalar_pol", "scalar-polarization known-bug inputs (scalar_pol_nan)"),
    ("oracle_qw_n", "quarter-wave TiO2/SiO2 mirror"),
    ("oracle_rand_n", "jittered quarter-wave TiO2/SiO2 mirror"),
    ("oracle_ge50_ir", "50 um Ge slab, transparent wavelengths (thick_layer_f32_phase)"),
    ("oracle_ge50", "50 um Ge slab, absorbing wavelengths"),
    ("oracle_ge", "Ge film on SiO2"),
    ("oracle_ito", "ITO film on SiO2"),
    ("oracle_tir", "TIR prism (glass/H 200 nm/air)"),
    ("oracle_ftir", "frustrated-TIR air gap between glass"),
    ("oracle_angle", "angle sweep, quickstart stack"),
)


def family(case_id):
    """Return the family key (longest matching prefix) of ``case_id``."""
    for key, _text in _FAMILIES:
        if case_id.startswith(key):
            return key
    return None


def description(case_id):
    """Return the human description for ``case_id`` (exact family match)."""
    key = family(case_id)
    for family_key, text in _FAMILIES:
        if family_key == key:
            return text
    return "TEST-05 oracle reference case"
