"""Parametric dispersion models as immutable pytrees.

Every parameter is a real leaf in the unit its name states, so models can be fitted, mapped with ``vmap``
and differentiated. Models extrapolate smoothly and never clamp; ``meta.wl_min_m`` and ``meta.wl_max_m`` hold
the range their parameters were fitted on.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TypeVar, dataclass_transform

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .. import units
from .dispersion import eps_drude_lorentz, eps_sellmeier, eps_tauc_lorentz, eps_to_nk, nk_cauchy
from .evaluate import nk
from .types import MaterialMeta

__all__ = ["Cauchy", "DrudeLorentz", "Sellmeier", "TaucLorentz", "register_model"]


_T = TypeVar("_T")


@dataclass_transform(frozen_default=True, kw_only_default=True, eq_default=False)
def register_model(cls: type[_T]) -> type[_T]:
    """Freeze ``cls`` and register it as a pytree: every field is a leaf except ``meta``."""
    cls = dataclass(frozen=True, eq=False, kw_only=True)(cls)
    data = [f.name for f in fields(cls) if f.name != "meta"]  # type: ignore[arg-type]
    return jax.tree_util.register_dataclass(cls, data_fields=data, meta_fields=["meta"])


def _complex(value, wl):
    return value.astype(jnp.result_type(wl, value, 1j))


def _osc(x, wl):
    """Oscillator parameters as an array ``(n_osc,)``; lists and scalars are accepted."""
    return jnp.atleast_1d(x if hasattr(x, "dtype") else jnp.asarray(x, wl.dtype))


@register_model
class Cauchy:
    """Transparent films: ``n = a + b/lam^2 + c/lam^4`` and an optional Urbach absorption tail."""

    a: ArrayLike
    b_um2: ArrayLike = 0.0
    c_um4: ArrayLike = 0.0
    k_amp: ArrayLike = 0.0
    k_decay_per_eV: ArrayLike = 0.0
    k_edge_eV: ArrayLike = 0.0
    meta: MaterialMeta = MaterialMeta("Cauchy")


@register_model
class Sellmeier:
    """Glasses and crystals: ``n^2 = 1 + offset + sum b lam^2 / (lam^2 - c)``, ``k = 0``."""

    b: ArrayLike
    c_um2: ArrayLike
    offset: ArrayLike = 0.0
    meta: MaterialMeta = MaterialMeta("Sellmeier")


@register_model
class DrudeLorentz:
    """Metals and transparent conductors: a Drude term plus Lorentz oscillators (energies in eV)."""

    eps_inf: ArrayLike
    plasma_eV: ArrayLike = 0.0
    gamma_drude_eV: ArrayLike = 1.0
    amp_eV2: ArrayLike = ()  # type: ignore[assignment]
    e0_eV: ArrayLike = ()  # type: ignore[assignment]
    gamma_eV: ArrayLike = ()  # type: ignore[assignment]
    meta: MaterialMeta = MaterialMeta("Drude-Lorentz")


@register_model
class TaucLorentz:
    """Amorphous semiconductors and many oxides; the oscillators share the gap ``eg_eV``."""

    eps_inf: ArrayLike
    eg_eV: ArrayLike
    a_eV: ArrayLike
    e0_eV: ArrayLike
    c_eV: ArrayLike
    meta: MaterialMeta = MaterialMeta("Tauc-Lorentz")


@nk.register
def _(m: Cauchy, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    value = nk_cauchy(wl / units.um, units.m_to_eV(wl), m.a, m.b_um2, m.c_um4, m.k_amp, m.k_decay_per_eV, m.k_edge_eV)
    return _complex(value, wl)


@nk.register
def _(m: Sellmeier, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    return _complex(eps_to_nk(eps_sellmeier(wl / units.um, _osc(m.b, wl), _osc(m.c_um2, wl), m.offset)), wl)


@nk.register
def _(m: DrudeLorentz, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    osc = (_osc(x, wl) for x in (m.amp_eV2, m.e0_eV, m.gamma_eV))
    return _complex(eps_to_nk(eps_drude_lorentz(units.m_to_eV(wl), m.eps_inf, m.plasma_eV, m.gamma_drude_eV, *osc)), wl)


@nk.register
def _(m: TaucLorentz, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    args = m.eps_inf, m.eg_eV, *(_osc(x, wl) for x in (m.a_eV, m.e0_eV, m.c_eV))
    return _complex(eps_to_nk(eps_tauc_lorentz(units.m_to_eV(wl), *args)), wl)
