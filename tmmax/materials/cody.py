"""The Cody-Lorentz model for amorphous semiconductors.

A. S. Ferlauto et al., J. Appl. Phys. 92, 2424 (2002). Above ``et_eV`` the absorption is a Cody band edge times a Lorentz oscillator, below it an
Urbach tail. The real part has no simple formula and comes from the Kramers-Kronig matrix.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .. import units
from .dispersion import eps_to_nk
from .evaluate import nk
from .kk import KKOperator, eps1_from_eps2, make_kk_operator
from .models import register_model
from .types import MaterialMeta

__all__ = ["CodyLorentz", "cody_lorentz", "eps2_cody_lorentz"]


def eps2_cody_lorentz(E, *, a_eV, e0_eV, gamma_eV, eg_eV, ep_eV, et_eV, eu_eV) -> Array:
    """Imaginary part of the permittivity at photon energies ``E`` in eV. Pure."""

    def band(x):
        cody = (x - eg_eV) ** 2 / ((x - eg_eV) ** 2 + ep_eV**2)
        return cody * a_eV * e0_eV * gamma_eV * x / ((x**2 - e0_eV**2) ** 2 + gamma_eV**2 * x**2)

    E = jnp.asarray(E)
    lit = E > 0
    x = jnp.where(lit, E, 1)
    tail = et_eV * band(et_eV) / x * jnp.exp(jnp.minimum(x - et_eV, 0) / eu_eV)
    return jnp.where(lit, jnp.where(E > et_eV, band(x), tail), 0)


@register_model
class CodyLorentz:
    """Parameters in eV; build it with :func:`cody_lorentz`."""

    eps_inf: ArrayLike
    a_eV: ArrayLike  # oscillator strength
    e0_eV: ArrayLike  # resonance
    gamma_eV: ArrayLike  # width
    eg_eV: ArrayLike  # gap
    ep_eV: ArrayLike  # transition from Cody to Lorentz
    et_eV: ArrayLike  # start of the Urbach tail, above the gap
    eu_eV: ArrayLike  # slope of the tail
    kk: KKOperator
    meta: MaterialMeta = MaterialMeta("Cody-Lorentz")


def cody_lorentz(
    *, a_eV, e0_eV, gamma_eV, eg_eV, ep_eV, et_eV, eu_eV, eps_inf=1.0, e_max_eV=None, n_grid: int = 1500, name="Cody-Lorentz"
) -> CodyLorentz:
    """Build the model with an energy grid that is fine around the gap (host side)."""
    if not float(et_eV) >= float(eg_eV):
        raise ValueError("et_eV must not be below eg_eV")
    top = 30 * float(e0_eV) if e_max_eV is None else float(e_max_eV)
    inner = 4 * float(e0_eV)
    grid = np.unique(np.concatenate([np.linspace(0, inner, 2 * n_grid // 3), np.geomspace(inner, top, n_grid - 2 * n_grid // 3)]))
    values = (eps_inf, a_eV, e0_eV, gamma_eV, eg_eV, ep_eV, et_eV, eu_eV)
    names = ("eps_inf", "a_eV", "e0_eV", "gamma_eV", "eg_eV", "ep_eV", "et_eV", "eu_eV")
    params = {k: jnp.asarray(v, jnp.result_type(float)) for k, v in zip(names, values)}
    return CodyLorentz(**params, kk=make_kk_operator(grid), meta=MaterialMeta(name))


@nk.register
def _(m: CodyLorentz, wavelength_m):
    E = units.HC_EV_M / jnp.asarray(wavelength_m)
    shape = {k: getattr(m, k) for k in ("a_eV", "e0_eV", "gamma_eV", "eg_eV", "ep_eV", "et_eV", "eu_eV")}
    eps1 = jnp.interp(E, m.kk.targets_eV, eps1_from_eps2(m.kk, eps2_cody_lorentz(m.kk.grid_eV, **shape), m.eps_inf))
    return eps_to_nk(eps1 + 1j * eps2_cody_lorentz(E, **shape))
