"""Collection probability ``f(z)`` of carriers made at depth ``z`` (from the top of a layer of thickness ``d``).

The external quantum efficiency of a layer is ``int_0^d f(z) a(z) dz``. ``a(z)`` is a sum of four exponentials
(``tmmax.fields.absorption_coefficients``) and so is every model here, except the table, which is piecewise linear. The
integrals are therefore closed forms, written with decaying exponentials only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..fields import AbsorptionCoefficients

__all__ = [
    "ConstantCollection",
    "ExcitonDiffusionCollection",
    "ExponentialCollection",
    "StepCollection",
    "TabulatedCollection",
]


def _phi(x):
    """``expm1(x) / x`` for complex ``x`` with ``Re x <= 0``; 1 at 0."""
    small = jnp.abs(x) < 1e-3
    safe = jnp.where(small, 1, x)
    series = 1 + x / 2 * (1 + x / 3 * (1 + x / 4))
    return jnp.where(small, series, jnp.expm1(safe) / safe)


def _exp_integral(rate, z1, z2):
    """``int_z1^z2 exp(rate z) dz`` scaled by ``exp(-max exponent)``: returns ``(scale exponent, value)``."""
    dz = z2 - z1
    grow = jnp.real(rate) > 0
    # factor out the end with the larger exponential, so that phi sees Re <= 0
    end = jnp.where(grow, z2, z1)
    step = jnp.where(grow, -rate, rate) * dz
    return rate * end, dz * _phi(step)


def _terms(c: AbsorptionCoefficients, layer: int):
    """``a(z) = Re sum_m A_m exp(o_m + s_m z)`` as a list of ``(A, o, s)``; the exponents never overflow inside the layer."""
    f, g, x, k2, b2 = (v[..., layer] for v in c[:5])
    d = c.thickness[layer]
    return [(f, 0 * k2, -k2 + 0j), (g, -k2 * d, k2 + 0j), (x, -1j * b2 * d / 2, 1j * b2)]


def _weighted(c, layer, pieces):
    """``int sum_p B_p exp(o_p + r_p z) a(z) dz`` over the interval of every piece ``(B, o, r, z1, z2)``."""
    total = 0.0
    for B, o, r, z1, z2 in pieces:
        for A, oa, s in _terms(c, layer):
            top, value = _exp_integral(s + r, z1, z2)
            total = total + jnp.real(A * B * jnp.exp(oa + o + top) * value)
    return total


def _model(cls=None, *, data, meta=()):
    def wrap(cls):
        cls = dataclass(frozen=True, eq=False)(cls)
        return jax.tree_util.register_dataclass(cls, data_fields=list(data), meta_fields=list(meta))

    return wrap


@_model(data=("eta",))
class ConstantCollection:
    """``f = eta`` everywhere."""

    eta: ArrayLike = 1.0

    def profile(self, z, d) -> Array:
        """``f`` at depths ``z``."""
        return jnp.broadcast_to(jnp.asarray(self.eta), jnp.shape(z))

    def weighted_integral(self, c: AbsorptionCoefficients, layer: int) -> Array:
        """``int f a dz`` with shape ``(n_angles, n_wl)``."""
        return _weighted(c, layer, [(self.eta, 0.0, 0.0, 0.0, c.thickness[layer])])


@_model(data=("z1", "z2"))
class StepCollection:
    """``f = 1`` between two depths and 0 elsewhere (dead layers)."""

    z1: ArrayLike
    z2: ArrayLike

    def profile(self, z, d) -> Array:
        return jnp.where((z >= self.z1) & (z <= self.z2), 1.0, 0.0)

    def weighted_integral(self, c, layer) -> Array:
        d = c.thickness[layer]
        z1, z2 = jnp.clip(jnp.asarray(self.z1), 0, d), jnp.clip(jnp.asarray(self.z2), 0, d)
        return _weighted(c, layer, [(1.0, 0.0, 0.0, z1, jnp.maximum(z1, z2))])


@_model(data=("length", "junction_z"))
class ExponentialCollection:
    """``f = exp(-|z - junction_z| / length)``: diffusion to a junction at ``junction_z`` in a thick layer."""

    length: ArrayLike
    junction_z: ArrayLike = 0.0

    def profile(self, z, d) -> Array:
        return jnp.exp(-jnp.abs(z - self.junction_z) / self.length)

    def weighted_integral(self, c, layer) -> Array:
        d = c.thickness[layer]
        z0, r = jnp.clip(jnp.asarray(self.junction_z), 0, d), 1 / jnp.asarray(self.length)
        shift = self.junction_z * r
        return _weighted(c, layer, [(1.0, -shift, r, 0.0, z0), (1.0, shift, -r, z0, d)])


@_model(data=("length", "eta"), meta=("side", "electrode"))
class ExcitonDiffusionCollection:
    """Excitons diffuse to a dissociating interface at the ``side`` of the layer; ``length^2 f'' = f``.

    The other face is a ``"quenching"`` electrode (``f = 0``) or a ``"blocking"`` one (``f' = 0``).
    """

    length: ArrayLike
    eta: ArrayLike = 1.0
    side: str = field(default="back")  # "back" = bottom of the layer, "front" = top
    electrode: str = field(default="quenching")

    def _sign(self):
        if self.side not in ("back", "front") or self.electrode not in ("quenching", "blocking"):
            raise ValueError("side must be 'back' or 'front' and electrode 'quenching' or 'blocking'")
        return -1.0 if self.electrode == "quenching" else 1.0

    def profile(self, z, d) -> Array:
        s, r = self._sign(), 1 / jnp.asarray(self.length)
        x = z if self.side == "back" else d - z
        return self.eta * (jnp.exp((x - d) * r) + s * jnp.exp(-(x + d) * r)) / self._norm(s, r, d)

    def _norm(self, s, r, d):
        return -jnp.expm1(-2 * d * r) if s < 0 else 1 + jnp.exp(-2 * d * r)

    def weighted_integral(self, c, layer) -> Array:
        d = c.thickness[layer]
        s, r = self._sign(), 1 / jnp.asarray(self.length)
        B = self.eta / self._norm(s, r, d)
        if self.side == "back":  # exp((z-d)/L) + s exp(-(z+d)/L)
            pieces = [(B, -d * r, r, 0.0, d), (s * B, -d * r, -r, 0.0, d)]
        else:  # exp(-z/L) + s exp((z-2d)/L)
            pieces = [(B, 0.0, -r, 0.0, d), (s * B, -2 * d * r, r, 0.0, d)]
        return _weighted(c, layer, pieces)


@_model(data=("z_grid", "values"))
class TabulatedCollection:
    """``f`` linear between the points ``(z_grid, values)`` and constant outside them."""

    z_grid: Array
    values: Array

    def profile(self, z, d) -> Array:
        return jnp.interp(z, jnp.asarray(self.z_grid), jnp.asarray(self.values))

    def weighted_integral(self, c, layer, nodes: int = 24) -> Array:
        """Gauss-Legendre quadrature on every table segment (exact up to the fringes inside one segment)."""
        from ..fields import evaluate_absorption

        d = c.thickness[layer]
        x, w = np.polynomial.legendre.leggauss(nodes)
        inner = jnp.clip(jnp.asarray(self.z_grid, d.dtype), 0, d)
        edges = jnp.concatenate([jnp.zeros(1, d.dtype), inner, d[None]])
        half = jnp.diff(edges) / 2
        z = (edges[:-1] + half)[:, None] + half[:, None] * jnp.asarray(x, d.dtype)
        a = evaluate_absorption(c, jnp.full(z.size, layer), z.ravel())
        weight = (half[:, None] * jnp.asarray(w, d.dtype)).ravel() * self.profile(z.ravel(), d)
        return a @ weight
