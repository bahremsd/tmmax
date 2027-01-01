"""Alloys: a material measured at a few compositions and interpolated in between."""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .dispersion import eps_to_nk
from .evaluate import in_range, nk
from .models import register_model
from .types import MaterialMeta

__all__ = ["CompositionPoint", "CompositionSeries", "at_composition", "composition_nk", "composition_series"]


class CompositionSeries(NamedTuple):
    """Members at ascending compositions ``x``."""

    members: tuple
    x: Array


@register_model
class CompositionPoint:
    """The alloy at composition ``x``: the permittivity is a straight line between the two nearest members."""

    members: Any
    x_members: ArrayLike
    x: ArrayLike
    meta: MaterialMeta = MaterialMeta("alloy")


def composition_series(members: Sequence, x_values) -> CompositionSeries:
    """Sort and check the members (host side)."""
    x = np.asarray(x_values, float)
    if len(members) != x.size or x.size < 2 or len(set(x.tolist())) != x.size:
        raise ValueError("give at least two members, one per composition, with different compositions")
    order = np.argsort(x)
    return CompositionSeries(tuple(members[i] for i in order), jnp.asarray(x[order], jnp.result_type(float)))


def at_composition(series: CompositionSeries, x) -> CompositionPoint:
    """The material at composition ``x``; beyond the ends the last member is used. Pure and differentiable in ``x``."""
    return CompositionPoint(members=series.members, x_members=series.x, x=x)


@nk.register
def _(m: CompositionPoint, wavelength_m):
    eps = jnp.stack([jnp.broadcast_to(nk(c, wavelength_m), jnp.shape(wavelength_m)) for c in m.members]) ** 2
    xs = jnp.asarray(m.x_members)
    x = jnp.clip(jnp.asarray(m.x, xs.dtype), xs[0], xs[-1])
    i = jnp.clip(jnp.searchsorted(xs, x, side="right") - 1, 0, xs.shape[0] - 2)
    w = (x - xs[i]) / (xs[i + 1] - xs[i])
    return eps_to_nk((1 - w) * eps[i] + w * eps[i + 1])


@in_range.register
def _(m: CompositionPoint, wavelength_m):
    return jnp.all(jnp.stack([in_range(c, wavelength_m) for c in m.members]), 0)


def composition_nk(series: CompositionSeries, x, wavelengths) -> Array:
    """``(n_wl, K)`` index columns for compositions ``x (K,)``, for graded layers. Pure."""
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    return jax.vmap(lambda v: nk(at_composition(series, v), wl), out_axes=1)(jnp.asarray(x))
