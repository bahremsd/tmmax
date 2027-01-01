"""Build materials from numbers and arrays in memory (pure, no files)."""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import numpy as np

from .. import units
from .interp import make_tabulated
from .types import Constant, MaterialMeta, Tabulated

__all__ = ["constant", "from_arrays"]

_TO_METRES = {
    "m": lambda x: x,
    "um": lambda x: x * units.um,
    "nm": lambda x: x * units.nm,
    "eV": units.eV_to_m,
    "cm-1": units.wavenumber_cm1_to_m,
}


def constant(n, k=0.0, *, name: str = "constant") -> Constant:
    """A constant index. ``n`` may be complex, ``n + i k`` with ``k > 0`` for loss."""
    dtype = jnp.result_type(float)
    if jnp.iscomplexobj(n):
        n, k = jnp.real(n), jnp.imag(n) + k
    return Constant(jnp.asarray(n, dtype), jnp.asarray(k, dtype), MaterialMeta(name))


def from_arrays(
    wavelength,
    n,
    k=None,
    *,
    unit: Literal["m", "um", "nm", "eV", "cm-1"],
    name: str = "custom",
    interp: str = "linear",
    extrapolation: str = "clamp",
    space: str = "wavelength",
    log_k: bool = False,
    allow_gain: bool = False,
    **meta,
) -> Tabulated:
    """A tabulated material from host arrays.

    ``unit`` is the unit of ``wavelength`` and is required; photon energy (``"eV"``) and wavenumber
    (``"cm-1"``) are converted. The rows are sorted by wavelength. ``interp``, ``space`` and ``log_k`` choose the interpolation
    (``tmmax.materials.make_tabulated``). Extra keywords are fields of
    ``MaterialMeta`` (``source``, ``doi``, ``method``, ``temperature_K``, ...).
    """
    if unit not in _TO_METRES:
        raise ValueError(f"unit must be one of {sorted(_TO_METRES)}, got {unit!r}")
    x = np.asarray(wavelength, float)
    n = np.asarray(n)
    if k is None:
        k = np.imag(n)
    n, k = np.real(n).astype(float), np.asarray(k, float)
    if not (x.ndim == 1 and x.shape == n.shape == k.shape and x.size >= 2):
        raise ValueError(f"wavelength, n and k must be 1-D with equal length >= 2; got {x.shape}, {n.shape}, {k.shape}")
    x = _TO_METRES[unit](x)
    order = np.argsort(x, kind="stable")
    x, n, k = x[order], n[order], k[order]
    info = MaterialMeta(name=name, wl_min_m=float(x[0]), wl_max_m=float(x[-1]), allow_gain=allow_gain, **meta)
    dtype = jnp.result_type(float)
    table = (jnp.asarray(a, dtype) for a in (x, n, k))
    if interp == "linear" and space == "wavelength" and not log_k:
        return Tabulated(*table, interp, extrapolation, info)  # type: ignore[arg-type, call-arg]
    return make_tabulated(*table, interp=interp, space=space, log_k=log_k, extrapolation=extrapolation, meta=info)
