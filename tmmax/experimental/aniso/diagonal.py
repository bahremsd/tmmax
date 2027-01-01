"""Layers with principal axes along ``x``, ``y`` and ``z``: s and p light do not mix, so the 2x2 solver of the core is enough.

s light sees ``n_y``. For p light the normal wavevector is ``q = sqrt(eps_x (1 - xi^2 / eps_z))`` and the admittance ``eps_x / q``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...core import coherent, coherent_point
from ...core.interfaces import InterfaceCoeffs, fresnel_coefficients
from ...core.kz import xi_from_angle
from ...core.types import CoreResult, PolPair

__all__ = ["PrincipalParams", "check_principal_stack", "principal_p_coefficients", "rt_diagonal"]


class PrincipalParams(NamedTuple):
    nx_i: Array  # index along x above and below each interface, (N+1,)
    nx_j: Array


def principal_p_coefficients(n_i, n_j, q_i, q_j, k0, params: PrincipalParams, *, polarization) -> InterfaceCoeffs:
    """Fresnel coefficients with ``n_x`` in place of the index; ``q`` comes from an effective index."""
    return fresnel_coefficients(params.nx_i, params.nx_j, q_i, q_j, k0, polarization=polarization)


def rt_diagonal(
    nk_xyz, thickness, wavelengths, angles=None, *, xi=None, polarization: str = "s", azimuth_quarter_turns: int = 0
) -> CoreResult | PolPair:
    """Reflection and transmission of a stack with indices ``nk_xyz (n_wl, N+2, 3)``; results ``(n_angles, n_wl)``.

    Both outer media must be isotropic. ``azimuth_quarter_turns=1`` turns the sample by 90 degrees (``x`` and ``y`` change places). ``polarization`` is
    ``"s"``, ``"p"`` or ``"both"``.
    """
    n = jnp.asarray(nk_xyz) + 0j
    nx, ny, nz = (n[..., i] for i in ((1, 0, 2) if azimuth_quarter_turns % 2 else (0, 1, 2)))
    wl, d = jnp.asarray(wavelengths, jnp.real(n).dtype), jnp.asarray(thickness, jnp.real(n).dtype)
    grid = xi_from_angle(nx[:, 0], jnp.asarray(angles)[:, None]) if xi is None else jnp.asarray(xi)[:, None]
    grid = jnp.broadcast_to(grid, (grid.shape[0], wl.shape[0]))
    s = coherent(ny, d, wl, grid, polarization="s") if polarization in ("s", "both") else None
    if polarization == "s":
        return s  # type: ignore[return-value]

    def point(x, z, w, xi):
        effective = jnp.sqrt(x * x + xi * xi * (1 - x * x / (z * z)))
        return coherent_point(
            effective, d, w, xi, polarization="p", interface_fn=principal_p_coefficients, interface_params=PrincipalParams(x[:-1], x[1:])
        )

    p = jax.vmap(jax.vmap(point), (None, None, None, 0))(nx, nz, wl, grid)
    if polarization == "p":
        return p
    if polarization == "both":
        return PolPair(s=s, p=p)
    raise ValueError(f"polarization must be 's', 'p' or 'both', got {polarization!r}")


def check_principal_stack(nk_xyz, *, rtol: float = 1e-6) -> list[str]:
    """Reasons why :func:`rt_diagonal` does not apply (host side)."""
    n = np.asarray(nk_xyz)
    out = []
    for name, i in (("first", 0), ("last", -1)):
        m = n[:, i]
        if np.abs(m - m[:, :1]).max() > rtol * np.abs(m).max():
            out.append(f"the {name} medium is anisotropic; use aniso_rt with an AnisotropicHalfSpace")
    if (np.abs(n[..., 2]) < 1e-3).any():
        out.append("n_z is almost 0: the normal wavevector of p light diverges")
    return out
