"""Closed forms to check a calculation against (pure)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from .units import C_M_PER_FS

__all__ = ["gti_gdd", "gti_group_delay", "qw_center_delay", "sellmeier_gvd"]


def gti_group_delay(omega, *, R, t0_fs, phase_offset=0.0) -> Array:
    """Group delay in fs of a Gires-Tournois interferometer: front reflectance ``R``, round trip ``t0_fs``, perfect back mirror."""
    a = jnp.sqrt(R)
    return t0_fs * (1 - R) / (1 + R - 2 * a * jnp.cos(omega * t0_fs + phase_offset))


def gti_gdd(omega, *, R, t0_fs, phase_offset=0.0) -> Array:
    """GDD in fs^2 of the same interferometer."""
    a, x = jnp.sqrt(R), omega * t0_fs + phase_offset
    return -2 * t0_fs**2 * a * (1 - R) * jnp.sin(x) / (1 + R - 2 * a * jnp.cos(x)) ** 2


def qw_center_delay(n0, n_high, n_low, center_wavelength_m, *, first: str = "H") -> Array:
    """Group delay in fs at the centre of a thick quarter-wave mirror whose first layer is ``"H"`` or ``"L"``.

    D. I. Babic and S. W. Corzine, IEEE J. Quantum Electron. 28, 514 (1992).
    """
    half_period = jnp.asarray(center_wavelength_m) / (2 * C_M_PER_FS)
    if first == "H":
        return half_period * n0 / (n_high - n_low)
    if first == "L":
        return half_period * n_high * n_low / (n0 * (n_high - n_low))
    raise ValueError(f"first must be 'H' or 'L', got {first!r}")


def sellmeier_gvd(wavelength_m, b, c_um2) -> Array:
    """Group velocity dispersion in fs^2/mm of ``n^2 = 1 + sum b lam^2 / (lam^2 - c)``."""
    lam = jnp.asarray(wavelength_m)[..., None] * 1e6
    b, c = jnp.asarray(b), jnp.asarray(c_um2)
    d = lam**2 - c
    n2 = 1 + jnp.sum(b * lam**2 / d, -1)
    first = jnp.sum(-2 * b * c * lam / d**2, -1)
    second = jnp.sum(2 * b * c * (3 * lam**2 + c) / d**3, -1)
    n = jnp.sqrt(n2)
    curvature = second / (2 * n) - first**2 / (4 * n**3)  # um^-2
    speed = C_M_PER_FS * 1e6  # um per fs
    return lam[..., 0] ** 3 / (2 * np.pi * speed**2) * curvature * 1e3
