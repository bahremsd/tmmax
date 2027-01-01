"""Materials whose index depends on the temperature.

The temperature is a number inside the material, so it can be mapped with ``vmap`` and differentiated. Set it for a whole stack with
:func:`at_temperature`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .dispersion import eps_to_nk
from .evaluate import in_range, nk
from .mixtures import Mixture
from .models import register_model
from .types import MaterialMeta, Tabulated

__all__ = [
    "PhaseChange",
    "SchottThermal",
    "TempSellmeier",
    "TempSeries",
    "ThermoOptic",
    "at_temperature",
    "has_thermal_data",
    "phase_fraction",
    "temperature_series",
]


@register_model
class ThermoOptic:
    """``n(T) = n(T0) + dn_dT (T - T0)``, and the same for ``k``."""

    base: Any
    dn_dT: ArrayLike  # 1/K
    dk_dT: ArrayLike = 0.0
    T0_K: ArrayLike = 293.15  # temperature at which ``base`` is valid
    temperature_K: ArrayLike = 293.15
    meta: MaterialMeta = MaterialMeta("thermo-optic")


@register_model
class SchottThermal:
    """Change of the index of a glass by the formula of the SCHOTT data sheets (TIE-19); valid from -100 to 140 C.

    ``dn = (n^2 - 1) / (2 n) [D0 t + D1 t^2 + D2 t^3 + (E0 t + E1 t^2) / (lam^2 - lam_tk^2)]`` with ``t = T - T0`` and ``lam`` in micrometres.
    """

    base: Any
    D0: ArrayLike
    D1: ArrayLike
    D2: ArrayLike
    E0: ArrayLike
    E1: ArrayLike
    lam_tk_um: ArrayLike
    T0_K: ArrayLike = 293.15
    temperature_K: ArrayLike = 293.15
    meta: MaterialMeta = MaterialMeta("Schott thermal")


@register_model
class TempSellmeier:
    """``n^2 = 1 + sum S_i(T) lam^2 / (lam^2 - L_i(T)^2)``; row ``i`` of ``S`` and ``L`` holds polynomial coefficients in kelvin, constant term first.

    The form of B. J. Frey, D. B. Leviton and T. J. Madison, Proc. SPIE 6273, 62732J (2006), with ``L`` in micrometres.
    """

    S: ArrayLike  # (n_terms, degree + 1)
    L: ArrayLike
    temperature_K: ArrayLike = 293.15
    meta: MaterialMeta = MaterialMeta("Sellmeier(T)")


@register_model
class TempSeries:
    """Tables of one material at ascending temperatures on common wavelengths, joined by straight lines; build with :func:`temperature_series`."""

    wavelength_m: ArrayLike  # (M,)
    temperatures_K: ArrayLike  # (n_T,)
    n: ArrayLike  # (n_T, M)
    k: ArrayLike
    temperature_K: ArrayLike = 293.15
    meta: MaterialMeta = MaterialMeta("temperature series")


@partial(jax.tree_util.register_dataclass, data_fields=["low", "high", "T_c_K", "width_K", "temperature_K"], meta_fields=["model"])
@dataclass(frozen=True, eq=False)
class PhaseChange:
    """A material that changes from ``low`` to ``high`` around ``T_c_K``; in between it is a mixture of both phases."""

    low: Any
    high: Any
    T_c_K: ArrayLike
    width_K: ArrayLike = 1.0
    temperature_K: ArrayLike = 293.15
    model: str = "bruggeman"


_THERMAL = (ThermoOptic, SchottThermal, TempSellmeier, TempSeries, PhaseChange)


def at_temperature(tree, temperature_K):
    """Set the temperature of every thermal material inside a material, a tuple of materials or a ``Stack``. Pure."""

    def visit(x):
        if isinstance(x, _THERMAL):
            inner = {f.name: at_temperature(getattr(x, f.name), temperature_K) for f in dataclasses.fields(x) if f.name in ("base", "low", "high")}
            return dataclasses.replace(x, temperature_K=temperature_K, **inner)
        return x

    return jax.tree_util.tree_map(visit, tree, is_leaf=lambda x: isinstance(x, _THERMAL))


def has_thermal_data(tree) -> bool:
    """Does anything in here depend on the temperature?"""
    leaves = jax.tree_util.tree_leaves(tree, is_leaf=lambda x: isinstance(x, _THERMAL))
    return any(isinstance(x, _THERMAL) for x in leaves)


def phase_fraction(temperature_K, T_c_K, width_K) -> Array:
    """Share of the high-temperature phase: a smooth step of the given width. No hysteresis."""
    return jax.nn.sigmoid((jnp.asarray(temperature_K) - T_c_K) / width_K)


def temperature_series(tables: Sequence[Tabulated], temperatures_K, *, name="temperature series") -> TempSeries:
    """Join tables measured at several temperatures (host side): sorted, on the common wavelength range."""
    T = np.asarray(temperatures_K, float)
    if len(tables) != T.size or T.size < 2 or len(set(T.tolist())) != T.size:
        raise ValueError("give at least two tables, one per temperature, with different temperatures")
    order = np.argsort(T)
    tables = [tables[i] for i in order]
    lo = max(float(t.wavelength_m[0]) for t in tables)
    hi = min(float(t.wavelength_m[-1]) for t in tables)
    if lo >= hi:
        raise ValueError("the tables have no common wavelength range")
    wl = np.unique(np.concatenate([np.asarray(t.wavelength_m, float) for t in tables]))
    wl = wl[(wl >= lo) & (wl <= hi)]
    z = np.stack([np.asarray(nk(t, jnp.asarray(wl))) for t in tables])
    put = lambda x: jnp.asarray(x, jnp.result_type(float))  # noqa: E731
    return TempSeries(
        wavelength_m=put(wl),
        temperatures_K=put(T[order]),
        n=put(z.real),
        k=put(z.imag),
        temperature_K=put(T[order][0]),
        meta=MaterialMeta(name, wl_min_m=float(lo), wl_max_m=float(hi)),
    )


@nk.register
def _(m: ThermoOptic, wavelength_m):
    t = jnp.asarray(m.temperature_K) - m.T0_K
    return nk(m.base, wavelength_m) + (m.dn_dT + 1j * jnp.asarray(m.dk_dT)) * t


@nk.register
def _(m: SchottThermal, wavelength_m):
    z = nk(m.base, wavelength_m)
    n, um, t = z.real, jnp.asarray(wavelength_m) * 1e6, jnp.asarray(m.temperature_K) - m.T0_K
    bracket = m.D0 * t + m.D1 * t**2 + m.D2 * t**3 + (m.E0 * t + m.E1 * t**2) / (um**2 - jnp.asarray(m.lam_tk_um) ** 2)
    return z + (n**2 - 1) / (2 * n) * bracket


@nk.register
def _(m: TempSellmeier, wavelength_m):
    um2 = (jnp.asarray(wavelength_m) * 1e6)[..., None] ** 2
    S, L = jnp.asarray(m.S, um2.dtype), jnp.asarray(m.L, um2.dtype)
    powers = jnp.asarray(m.temperature_K, um2.dtype) ** jnp.arange(S.shape[-1])
    return eps_to_nk(1 + jnp.sum((S @ powers) * um2 / (um2 - (L @ powers) ** 2), -1) + 0j)


@nk.register
def _(m: TempSeries, wavelength_m):
    wl, T = jnp.asarray(wavelength_m), jnp.asarray(m.temperatures_K)
    x = jnp.clip(jnp.asarray(m.temperature_K, T.dtype), T[0], T[-1])
    i = jnp.clip(jnp.searchsorted(T, x, side="right") - 1, 0, T.shape[0] - 2)
    w = (x - T[i]) / (T[i + 1] - T[i])
    line = lambda table: jnp.interp(wl, jnp.asarray(m.wavelength_m), (1 - w) * table[i] + w * table[i + 1])  # noqa: E731
    return line(jnp.asarray(m.n)) + 1j * line(jnp.asarray(m.k))


@nk.register
def _(m: PhaseChange, wavelength_m):
    f = phase_fraction(m.temperature_K, m.T_c_K, m.width_K)
    return nk(Mixture((m.low, m.high), jnp.stack([1 - f, f]), m.model), wavelength_m)


@in_range.register(ThermoOptic)
@in_range.register(SchottThermal)
def _(m, wavelength_m):
    return in_range(m.base, wavelength_m)


@in_range.register
def _(m: TempSeries, wavelength_m):
    wl = jnp.asarray(wavelength_m)
    return (wl >= m.wavelength_m[0]) & (wl <= m.wavelength_m[-1])  # type: ignore[call-overload, index]


@in_range.register
def _(m: PhaseChange, wavelength_m):
    return in_range(m.low, wavelength_m) & in_range(m.high, wavelength_m)
