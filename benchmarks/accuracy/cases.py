"""Pure case builders for the TEST-09 accuracy benchmark.

Every builder returns a :class:`Case` and never touches JAX, the legacy solver
or a global RNG.  Two data paths exist, exactly as the guide requires:

* **materials** — names resolved through ``tmmax.data.create_data``; the nk the
  oracle sees is produced by the same ``create_nk_list`` call the legacy kernel
  uses, so both codes read identical numbers;
* **constants** — a hand-made ``(n_materials, 3, n_wavelengths)`` table in the
  legacy layout ``[wavelength_m, n, k]`` (see ``data.py`` ``create_data``).

Thicknesses and wavelengths are rounded through float32 once (``_f32``) and
stored as float64, like ``tests/reference/cases_oracle.py``, so every code sees
the same numbers despite the float32 legacy data path.

Running this module directly prints every case and evaluates the float64 oracle
only (no tmmax solver call).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

DEG = math.pi / 180.0

#: Random-stack seeds (fixed; sizes are fixed too).
SEED = 20261114

#: Long-side band-edge wavelength of the 50-layer quarter-wave mirror at normal
#: incidence: the oracle reflectance crosses 0.5 at 666.8 nm, rounded to 1 nm.
BAND_EDGE_NM = 667.0

#: Constant-index model for the #45 notch.  BK7 is *not* in the database, so the
#: design is evaluated with declared constants, not the real materials of #45.
BK7_N = 1.5168
H_N = 2.3
L_N = 1.46

#: Quarter-wave thicknesses of the database mirror at 550 nm.
QW_TIO2 = 57.2e-9
QW_SIO2 = 94.2e-9

#: Blocking-filter case: 26-layer quarter-wave mirror, 60 wavelengths.
BLOCK_WAVELENGTHS_NM = tuple(np.linspace(505.0, 610.0, 60))


class Case(NamedTuple):
    """One accuracy case; a plain data record (no validation here)."""

    id: str
    family: str
    labels: tuple[str, ...]
    thickness_m: tuple[float, ...]
    wavelengths_m: tuple[float, ...]
    angles_rad: tuple[float, ...]
    polarization: str
    constants: tuple[tuple[str, complex], ...] | None
    incoherent: tuple[bool, ...] | None
    seed: int | None
    lossless: bool
    ref_id: str | None
    byrnes_max_points: int

    @property
    def n_layers(self) -> int:
        return len(self.thickness_m)


def _f32(value) -> float:
    return float(np.float32(value))


def _m(nm) -> float:
    return _f32(nm * 1e-9)


def _deg(angle) -> float:
    return _f32(angle * DEG)


def _material_within(name, thickness_nm):
    return _f32(thickness_nm * 1e-9)


def _material_case(case_id, family, labels, thickness_nm, wavelengths_nm,
                   angles_deg, pol, *, ref_id=None, lossless=False):
    return Case(
        id=case_id,
        family=family,
        labels=tuple(labels),
        thickness_m=tuple(_material_within(n, t) for n, t in zip(labels[1:-1], thickness_nm)),
        wavelengths_m=tuple(_m(w) for w in wavelengths_nm),
        angles_rad=tuple(_deg(a) for a in angles_deg),
        polarization=pol,
        constants=None,
        incoherent=None,
        seed=None,
        lossless=lossless,
        ref_id=ref_id,
        byrnes_max_points=10**9,
    )


def _constant_case(case_id, family, labels, constants, thickness_nm, wavelengths_nm,
                   angles_deg, pol, *, incoherent=None, ref_id=None, lossless=False):
    return Case(
        id=case_id,
        family=family,
        labels=tuple(labels),
        thickness_m=tuple(_f32(t * 1e-9) for t in thickness_nm),
        wavelengths_m=tuple(_m(w) for w in wavelengths_nm),
        angles_rad=tuple(_deg(a) for a in angles_deg),
        polarization=pol,
        constants=tuple((name, complex(nk)) for name, nk in constants.items()),
        incoherent=None if incoherent is None else tuple(bool(x) for x in incoherent),
        seed=None,
        lossless=lossless,
        ref_id=ref_id,
        byrnes_max_points=10**9,
    )


def _qw_names_thickness(n_layers):
    """Alternating TiO2/SiO2 quarter-wave layers (database thicknesses)."""
    names = ["Air"]
    thickness = []
    for index in range(n_layers):
        names.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(QW_TIO2 if index % 2 == 0 else QW_SIO2)
    names.append("Air")
    return names, thickness


def _random_names_thickness(n_layers, seed):
    """Alternating TiO2/SiO2 with seeded random thicknesses (30-200 nm)."""
    rng = np.random.default_rng(seed)
    names = ["Air"]
    thickness = []
    for index in range(n_layers):
        names.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(float(rng.uniform(30.0, 200.0)))
    names.append("Air")
    return names, thickness


def _notch_labels():
    """Expand ``[(5H 5L)^2 (3H 3L)^9 (5H 5L)^2] 2H 1L`` to one symbol per layer.

    One layer per symbol: each symbol's thickness is its multiplier times the
    quarter-wave thickness at 550 nm, so 28 finite layers.
    """
    symbols = ["2H", "1L"]
    body = []
    body += ["5H", "5L"] * 2
    body += ["3H", "3L"] * 9
    body += ["5H", "5L"] * 2
    order = body + symbols
    return order


def _notch_thickness_nm():
    index = {name: nk for name, nk in
             (("BK7", BK7_N), ("H", H_N), ("L", L_N))}
    thickness = []
    for symbol in _notch_labels():
        multiplier = float(symbol[:-1])
        medium = "H" if symbol.endswith("H") else "L"
        qw_nm = 550.0 / (4.0 * index[medium])
        thickness.append(multiplier * qw_nm)
    return thickness


def _ge50_split():
    """Absorbing wavelengths of the 50 um Ge slab (FIX-04 regime)."""
    from reference.cases_oracle import ge50_split

    return ge50_split()[1]


def all_cases(max_layers: int = 1000) -> tuple[Case, ...]:
    """Return the fixed case list; ``max_layers`` caps only the deep mirrors."""
    cases: list[Case] = []

    # (a) analytic limits on constant-index media.
    cases.append(_constant_case(
        "an_single_interface_s", "analytic", ["Air", "Glass", "Glass"],
        {"Air": 1.0, "Glass": 1.5}, [100.0], [550.0], [0.0], "s", lossless=True))
    cases.append(_constant_case(
        "an_single_interface_p", "analytic", ["Air", "Glass", "Glass"],
        {"Air": 1.0, "Glass": 1.5}, [100.0], [550.0], [0.0], "p", lossless=True))
    cases.append(_constant_case(
        "an_brewster_p", "analytic", ["Air", "Glass", "Glass"],
        {"Air": 1.0, "Glass": 1.5}, [100.0], [550.0],
        [math.degrees(math.atan(1.5))], "p", lossless=True))
    for pol in ("s", "p"):
        cases.append(_constant_case(
            f"an_tir_{pol}", "analytic", ["Glass", "H", "Air"],
            {"Glass": 1.5, "H": 2.3, "Air": 1.0}, [200.0], [550.0],
            [60.0, 80.0], pol, lossless=True))
    for pol in ("s", "p"):
        cases.append(_constant_case(
            f"an_normal_{pol}", "analytic", ["Air", "Film", "Glass"],
            {"Air": 1.0, "Film": 2.0, "Glass": 1.5}, [180.0], [550.0],
            [0.0], pol, lossless=True))

    # (b) quarter-wave mirrors at band centre and at the long-side band edge.
    for n_layers in (10, 50, 100, 200, 400, 1000):
        if n_layers > max_layers:
            continue
        names, thickness_nm = _qw_names_thickness(n_layers)
        for pol in ("s", "p"):
            case = _material_case(
                f"qw_n{n_layers}_{pol}", "mirror", names,
                [t * 1e9 for t in thickness_nm], [550.0, BAND_EDGE_NM],
                [0.0, 45.0], pol, lossless=True)
            if n_layers >= 400:
                case = case._replace(byrnes_max_points=2)
            cases.append(case)

    # (c) seeded random TiO2/SiO2 stacks.
    for n_layers in (10, 50, 100, 200, 400, 1000):
        if n_layers > max_layers:
            continue
        names, thickness_nm = _random_names_thickness(n_layers, SEED + n_layers)
        for pol in ("s", "p"):
            if n_layers == 200:
                ref_id = f"oracle_rand_n200_{pol}"
                wl, ang = [500.0, 550.0, 700.0], [0.0, 30.0, 60.0]
            else:
                ref_id = None
                wl, ang = [550.0], [0.0, 30.0, 60.0]
            case = _material_case(
                f"rand_n{n_layers}_{pol}", "random", names, thickness_nm, wl, ang,
                pol, ref_id=ref_id, lossless=True)
            if n_layers >= 400:
                case = case._replace(byrnes_max_points=2)
            cases.append(case)

    # (d) absorbing films, an absorbing substrate and the 50 um Ge slab.
    for pol in ("s", "p"):
        cases.append(_material_case(
            f"ge_film_{pol}", "absorbing", ["Air", "Ge", "SiO2"], [100.0],
            [450.0, 550.0, 700.0], [0.0, 30.0, 60.0], pol))
        cases.append(_material_case(
            f"ito_film_{pol}", "absorbing", ["Air", "ITO", "SiO2"], [150.0],
            [450.0, 550.0, 650.0], [0.0, 30.0, 60.0], pol))
        cases.append(_material_case(
            f"absorbing_substrate_{pol}", "absorbing", ["Air", "SiO2", "Ge"],
            [200.0], [450.0, 550.0], [0.0, 30.0], pol))
    ge50_wl = list(_ge50_split())
    for pol in ("s", "p"):
        cases.append(_material_case(
            f"ge50_abs_{pol}", "absorbing", ["Air", "Ge", "Air"], [50e3],
            ge50_wl, [0.0, 30.0], pol, ref_id=f"oracle_ge50_{pol}"))

    # (e) partly incoherent stacks, at least one with k > 0 in the wafer.
    for pol in ("s", "p"):
        cases.append(_constant_case(
            f"incoh_abs_{pol}", "incoherent",
            ["Air", "Glass", "Abs", "Glass", "Air"],
            {"Air": 1.0, "Glass": 1.5, "Abs": 1.5 + 0.00527j},
            [1000.0, 10.0, 1000.0], [550.0, 650.0], [0.0, 30.0, 60.0], pol,
            incoherent=[False, True, False], ref_id=f"oracle_incoh_mixed_{pol}"))
        cases.append(_constant_case(
            f"incoh_double_{pol}", "incoherent",
            ["Air", "AbsA", "Glass", "AbsB", "Air"],
            {"Air": 1.0, "Glass": 1.5, "AbsA": 1.5 + 0.00527j, "AbsB": 1.5 + 0.00156j},
            [10000.0, 1000.0, 10000.0], [550.0], [0.0, 60.0], pol,
            incoherent=[True, False, True], ref_id=f"oracle_incoh_double_{pol}"))

    # (f) angle sweep on the quickstart stack.
    quick = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
    quick_thickness = [630.0, 200.0, 630.0, 200.0, 630.0, 200.0]
    for pol in ("s", "p"):
        cases.append(_material_case(
            f"angle_{pol}", "angle", quick, quick_thickness, [550.0, 650.0],
            [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0], pol, lossless=True,
            ref_id=None))

    # (g) #45 notch on a constant-index BK7 model (28 layers).
    notch_thickness = _notch_thickness_nm()
    for pol in ("s", "p"):
        cases.append(_constant_case(
            f"notch_{pol}", "notch", ["BK7"] + ["H" if s.endswith("H") else "L"
                                             for s in _notch_labels()] + ["Air"],
            {"BK7": BK7_N, "H": H_N, "L": L_N, "Air": 1.0},
            notch_thickness, [500.0, 550.0, 600.0], [0.0], pol, lossless=True))

    # Named blocking filter for the optical-density figure.
    names, thickness_nm = _qw_names_thickness(26)
    cases.append(_material_case(
        "block_qw_n26_s", "blocking", names, [t * 1e9 for t in thickness_nm],
        list(BLOCK_WAVELENGTHS_NM), [0.0], "s", lossless=True))

    return tuple(cases)


def material_data(case: Case):
    """Return ``(data, distribution)`` for a case (materials or constants)."""
    import jax.numpy as jnp

    from reference import synthetic
    from tmmax.data import create_data, material_distribution_to_set

    if case.constants is not None:
        materials = dict(case.constants)
        data, names = synthetic.constant_table(materials)
        distribution = synthetic.distribution(names, list(case.labels))
        return data, distribution
    material_set, distribution = material_distribution_to_set(list(case.labels))
    return create_data(material_set), distribution


def oracle_nk(case: Case) -> np.ndarray:
    """Live ``nk`` shaped ``(n_layers + 2, n_wl)``, the exact numbers tmmax sees."""
    import jax.numpy as jnp

    from tmmax.data import create_nk_list

    data, distribution = material_data(case)
    rows = [
        np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength)))
        for wavelength in case.wavelengths_m
    ]
    return np.stack(rows).T.astype(np.complex128)


def oracle_rt(case: Case):
    """Evaluate the float64 oracle on a case (no tmmax solver call)."""
    from oracle.smatrix_np import rt_oracle

    nk = oracle_nk(case)
    return rt_oracle(
        nk,
        np.asarray(case.thickness_m, dtype=np.float64),
        np.asarray(case.wavelengths_m, dtype=np.float64),
        np.asarray(case.angles_rad, dtype=np.float64),
        case.polarization,
        None if case.incoherent is None else np.asarray(case.incoherent, dtype=bool),
    )


def main() -> None:
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for path in (root / "tests", root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    for case in all_cases():
        waves = ", ".join(f"{w * 1e9:.1f}" for w in case.wavelengths_m)
        angles = ", ".join(f"{math.degrees(a):.2f}" for a in case.angles_rad)
        print(
            f"{case.id:<26} {case.family:<10} N={case.n_layers:<5} "
            f"wl_nm=[{waves}] deg=[{angles}] pol={case.polarization}"
        )
    print(f"{len(all_cases())} cases")


if __name__ == "__main__":
    main()
