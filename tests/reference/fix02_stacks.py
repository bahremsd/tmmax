"""Deterministic random stacks for the FIX-02 T1 regression against master.

The same generator feeds the untracked recorder (which runs the master worktree)
and ``tests/reference/test_tir_spr.py`` (which runs the fixed code). Everything
here is pure NumPy/JAX: no tmmax import, so the recorder can load it while a
master checkout of tmmax sits on ``sys.path``.

A stack is a dict with the legacy-kernel inputs:
``data``/``distribution`` (constant-refractive-index table), ``thickness``,
``wavelengths``, ``angles``, plus ``label`` and ``exit_kind``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from reference.synthetic import constant_table, distribution

SEED = 20261111
DEG = np.pi / 180.0

#: Grid used for every stack; the float32-rounded pi/2 is the grazing point.
ANGLE_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.0)
GRAZING_F32 = float(np.float32(np.pi / 2.0))

WAVELENGTH_POOL_NM = (400.0, 500.0, 550.0, 600.0, 700.0)
LAYER_POOL = (1, 2, 3, 4, 5, 8, 12, 20, 35, 60, 100, 150, 250, 300)

#: Exit media: lossless dielectric, lossy, metal, gain.
EXIT_KINDS = {
    "lossless": 1.0 + 0j,
    "lossy": 3.9 + 0.02j,
    "metal": 0.18 + 3.4j,
    "gain": 1.5 - 0.01j,
}

_INCIDENCE_LOSSLESS = (1.0 + 0j, 1.5 + 0j, 2.0 + 0j)
#: One in five stacks has a lossy incidence medium (kept inside the old numbers).
_INCIDENCE_LOSSY = 1.5 + 0.01j


def _angles(exit_kind):
    angles = [a * DEG for a in ANGLE_DEG]
    if exit_kind != "gain":
        angles.append(GRAZING_F32)
    return tuple(angles)


def _build(index, rng):
    exit_kind = ("lossless", "lossy", "metal", "gain")[index % 4]
    lossy_incidence = index % 5 == 3
    if lossy_incidence:
        incidence = _INCIDENCE_LOSSY
    else:
        incidence = _INCIDENCE_LOSSLESS[index % len(_INCIDENCE_LOSSLESS)]

    n_layers = int(rng.choice(LAYER_POOL))
    materials = {"inc": incidence}
    labels = ["inc"]
    thickness = []
    for layer in range(n_layers):
        name = f"layer{layer}"
        real = float(rng.uniform(1.2, 3.0))
        imag = float(rng.uniform(0.0, 0.05))
        materials[name] = complex(real, imag)
        labels.append(name)
        thickness.append(float(rng.uniform(50e-9, 300e-9)))
    materials["exit"] = EXIT_KINDS[exit_kind]
    labels.append("exit")

    data, names = constant_table(materials)
    dist = distribution(names, labels)

    count = int(rng.integers(3, 6))
    wavelengths = tuple(float(w * 1e-9) for w in rng.choice(WAVELENGTH_POOL_NM, size=count, replace=False))
    return {
        "label": f"random{index:02d}",
        "exit_kind": exit_kind,
        "incidence": incidence,
        "data": data,
        "distribution": dist,
        "thickness": np.asarray(thickness, dtype=np.float64),
        "wavelengths": wavelengths,
        "angles": _angles(exit_kind),
    }


def _gain_table_stack():
    materials = {"air": 1.0 + 0j, "sio2": 1.4755 + 0j, "gain": 1.5 - 0.01j}
    data, names = constant_table(materials)
    dist = distribution(names, ["air", "sio2", "gain"])
    return {
        "label": "gain_table",
        "exit_kind": "gain",
        "incidence": 1.0 + 0j,
        "data": data,
        "distribution": dist,
        "thickness": np.asarray([100e-9], dtype=np.float64),
        "wavelengths": (550e-9,),
        "angles": (0.0, 30.0 * DEG),
    }


def build_stacks():
    """Return the fixed 24 random stacks plus the gain-table stack first."""
    rng = np.random.default_rng(SEED)
    stacks = [_gain_table_stack()]
    stacks.extend(_build(index, rng) for index in range(24))
    return stacks


def run_stack(stack, polarization):
    """Run one stack through ``vectorized_coh_tmm`` and return ``(R, T)`` NumPy."""
    from tmmax.tmm import vectorized_coh_tmm

    flag = jnp.asarray([polarization == "p"])
    R, T = vectorized_coh_tmm(
        stack["data"],
        stack["distribution"],
        jnp.asarray(stack["thickness"]),
        jnp.asarray(stack["wavelengths"]),
        jnp.asarray(stack["angles"]),
        flag,
    )
    return np.asarray(R), np.asarray(T)


def regime_mask(stack):
    """Boolean ``(n_angles, n_wl)`` mask of the FIX-02 change regime.

    Uses the shared ``_contract.change_regime`` with the wider flip mask (a lossy
    exit is allowed): lossless incidence and either TIR into the exit or grazing.
    """
    from _contract import change_regime

    n0 = complex(stack["incidence"])
    n_exit = EXIT_KINDS[stack["exit_kind"]] if stack["label"] != "gain_table" else 1.5 - 0.01j
    angles = np.asarray(stack["angles"], dtype=np.float64)
    waves = np.asarray(stack["wavelengths"], dtype=np.float64)
    mask_1d = change_regime(n0, n_exit, angles, require_lossless_exit=False)
    return np.broadcast_to(mask_1d[:, None], (angles.size, waves.size))
