"""One case registry and reference-file loader for the physics reference suite.

Areas extend the suite by calling :func:`register` with a :class:`RefCase`.
Tolerances come only from ``tests/_contract.py``; bug markers only from
``tests/known_bugs.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest
from _contract import (
    SMALL_T_LOW,
    X64_REF,
    X64_XVER,
    assert_tier,
    x64_enabled,
)
from known_bugs import KNOWN_BUGS

DATA_DIR = Path(__file__).resolve().parent / "data"


class StackSpec(NamedTuple):
    """A stack: medium names (incidence .. exit) and finite-layer thicknesses in metres.

    ``incoherent`` has one flag per finite layer (``True`` = incoherent). When
    ``constants`` is set the names label synthetic constant-index media
    ``(name, complex nk)``; otherwise the names are tmmax database materials.
    """

    names: tuple[str, ...]
    thickness_m: tuple[float, ...]
    incoherent: tuple[bool, ...] | None = None
    constants: tuple[tuple[str, complex], ...] | None = None


class RefCase(NamedTuple):
    id: str
    kind: str  # "analytic" | "cross_code"
    stack: StackSpec
    wavelengths_m: tuple[float, ...]
    angles_rad: tuple[float, ...]
    polarization: str  # "s" | "p"
    n_layers: int
    bug: str | None = None
    requires: str | None = None


REGISTRY: dict[str, RefCase] = {}

#: Bug #48: every legacy kernel raises TypeError under x64 until FIX-01. FIX-01
#: removes this skip everywhere by setting ``KNOWN_BUGS["x64_crash"].fixed_in``.
LEGACY_X64_SKIP = pytest.mark.skipif(
    x64_enabled() and KNOWN_BUGS["x64_crash"].fixed_in is None,
    reason="#48: legacy kernels crash under x64 until FIX-01",
)


def register(case: RefCase) -> RefCase:
    if case.id in REGISTRY:
        raise ValueError(f"duplicate reference case id {case.id!r}")
    REGISTRY[case.id] = case
    return case


def load_reference(case_id: str) -> tuple[dict[str, np.ndarray], dict]:
    """Load the frozen arrays and provenance JSON for ``case_id``."""
    with np.load(DATA_DIR / f"{case_id}.npz", allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    provenance = json.loads((DATA_DIR / f"{case_id}.json").read_text(encoding="utf-8"))
    return arrays, provenance


def assert_same_nk(case: RefCase, stored_nk) -> None:
    """Fail with a clear message when the live nk differs from the stored nk."""
    live = case_nk(case)
    if live.shape != stored_nk.shape:
        raise AssertionError(f"nk mismatch for {case.id}: shape {live.shape} != {stored_nk.shape}")
    if x64_enabled():
        bound = 1e-15
    else:
        bound = np.finfo(np.float32).eps * np.maximum(1.0, np.abs(stored_nk))
    if not np.allclose(live, stored_nk, rtol=0.0, atol=bound):
        worst = float(np.max(np.abs(live - stored_nk)))
        raise AssertionError(
            f"nk mismatch for {case.id}: worst |diff| = {worst:.3e} (regenerate tests/reference/data under JAX_ENABLE_X64=1 after FIX-01)"
        )


def assert_matches(case: RefCase, actual, expected, *, is_T: bool) -> None:
    """Compare a kernel output to an independent reference under the D1 tiers.

    - x64: ``X64_REF`` (``n_layers <= 20``) or ``X64_XVER``.
    - float32: the T2 tier from ``assert_tier`` by ``n_layers``.
    - float32 with every expected T below ``SMALL_T_LOW``: assert finiteness and
      T >= 0, then the absolute T2 tier (the relative rule cannot resolve it);
      never return without comparing.
    """
    actual = np.asarray(actual)
    expected = np.asarray(expected).astype(actual.dtype)
    assert np.all(np.isfinite(actual)), f"{case.id}: output is not finite"
    if is_T:
        assert np.all(actual >= 0.0), f"{case.id}: transmittance is negative"
    if x64_enabled():
        tolerance = X64_REF if case.n_layers <= 20 else X64_XVER
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tolerance)
        return
    exact_zero = None
    if is_T:
        exact_zero = _exact_zero_mask(case, actual.shape)
        if not np.any(exact_zero):
            exact_zero = None
    if exact_zero is not None:
        assert_tier(
            actual,
            expected,
            tier="T2",
            n_layers=case.n_layers,
            is_T=is_T,
            exact_zero=exact_zero,
        )
        return
    if is_T and expected.size and np.all(expected < SMALL_T_LOW):
        assert_tier(actual, expected, tier="T2", n_layers=case.n_layers, is_T=False)
        return
    assert_tier(actual, expected, tier="T2", n_layers=case.n_layers, is_T=is_T)


def _exact_zero_mask(case: RefCase, shape):
    """``change_regime`` mask over ``(angle, wavelength)`` shaped outputs."""
    from _contract import change_regime

    nk = case_nk(case)
    angles = np.asarray(case.angles_rad, dtype=np.float32)
    full = np.zeros((angles.size, nk.shape[0]), dtype=bool)
    for j in range(nk.shape[0]):
        full[:, j] = change_regime(nk[j, 0], nk[j, -1], angles)
    shape = tuple(shape)
    if full.shape == shape:
        return full
    if shape == (angles.size,):
        return full[:, 0]
    if full.size == int(np.prod(shape)):
        return full.reshape(shape)
    # A caller sliced the output (for example T[:-1]); no exact-zero elements.
    return np.zeros(shape, dtype=bool)


def case_data(case: RefCase):
    """Return ``(data, distribution)`` for the legacy kernels."""
    from reference import synthetic
    from tmmax.data import create_data, material_distribution_to_set

    if case.stack.constants is not None:
        materials = dict(case.stack.constants)
        data, names = synthetic.constant_table(materials)
        distribution = synthetic.distribution(names, list(case.stack.names))
        return data, distribution
    material_set, distribution = material_distribution_to_set(list(case.stack.names))
    return create_data(material_set), distribution


def case_nk(case: RefCase) -> np.ndarray:
    """Live ``nk`` from ``create_nk_list``, shape ``(n_wl, N + 2)`` complex128."""
    from tmmax.data import create_nk_list

    data, distribution = case_data(case)
    rows = [np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength))) for wavelength in case.wavelengths_m]
    return np.stack(rows).astype(np.complex128)


def _polarization_array(case: RefCase):
    return jnp.asarray([case.polarization == "p"])


def _coherency(case: RefCase):
    flags = case.stack.incoherent
    if flags is None:
        return None
    return jnp.asarray([1 if flag else 0 for flag in flags])


def run_tmm(case: RefCase):
    """Run the public ``tmm`` entry point (real-material stacks only)."""
    from tmmax.tmm import tmm

    thickness = jnp.asarray(case.stack.thickness_m)
    wavelengths = jnp.asarray(case.wavelengths_m)
    angles = jnp.asarray(case.angles_rad)
    R, T = tmm(
        list(case.stack.names),
        thickness,
        wavelengths,
        angles,
        coherency_list=_coherency(case),
        polarization=case.polarization,
    )
    return np.asarray(R), np.asarray(T)


def run_coherent(case: RefCase, *, wavelengths=None, angles=None):
    from tmmax.tmm import vectorized_coh_tmm

    data, distribution = case_data(case)
    wavelengths = case.wavelengths_m if wavelengths is None else wavelengths
    angles = case.angles_rad if angles is None else angles
    R, T = vectorized_coh_tmm(
        data,
        distribution,
        jnp.asarray(case.stack.thickness_m),
        jnp.asarray(wavelengths),
        jnp.asarray(angles),
        _polarization_array(case),
    )
    return np.asarray(R), np.asarray(T)


def run_incoherent(case: RefCase):
    from tmmax.tmm import find_coh_and_incoh_indices, vectorized_incoh_tmm

    data, distribution = case_data(case)
    coherency = _coherency(case)
    groups_f, incoh_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))
    R, T = vectorized_incoh_tmm(
        data,
        distribution,
        jnp.asarray(case.stack.thickness_m),
        groups_f,
        incoh_f,
        index_f,
        groups_b,
        index_b,
        jnp.asarray(case.wavelengths_m),
        jnp.asarray(case.angles_rad),
        _polarization_array(case),
    )
    return np.asarray(R), np.asarray(T)


def run_case(case: RefCase):
    """Run the case through the appropriate legacy kernel."""
    if case.stack.constants is not None:
        if case.stack.incoherent is not None and any(case.stack.incoherent):
            return run_incoherent(case)
        return run_coherent(case)
    return run_tmm(case)
