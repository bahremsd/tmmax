"""Losses and optimiser terms for a target colour. All of them are squared errors with finite gradients."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..optim import Term
from ._safe import hypot
from .difference import delta_E2000_squared
from .stack_color import spectrum_to_color
from .weights import ColorimetricWeights

__all__ = [
    "color_target_loss",
    "color_target_term",
    "hue_chroma_loss",
    "hue_chroma_term",
    "luminous_target_loss",
    "luminous_term",
    "pattern_invisibility_loss",
]

_SQUARED = {
    "dE2000_squared": delta_E2000_squared,
    "dE76_squared": lambda a, b: jnp.sum((jnp.asarray(a) - jnp.asarray(b)) ** 2, -1),
}


def _hinge(x, beta):
    return jax.nn.softplus(beta * x) / beta


def color_target_loss(Lab, target_Lab, *, metric="dE2000_squared", tolerance=0.0, beta=50.0) -> Array:
    """Squared colour difference; differences below ``tolerance`` cost almost nothing. ``metric``: ``"dE2000_squared"`` or ``"dE76_squared"``."""
    if metric not in _SQUARED:
        raise ValueError(f"metric must be one of {list(_SQUARED)}, got {metric!r}")
    d2 = _SQUARED[metric](Lab, target_Lab)
    return jnp.where(jnp.asarray(tolerance) > 0, _hinge(d2 - jnp.asarray(tolerance) ** 2, beta), d2)


def hue_chroma_loss(Lab, *, hue_deg=None, hue_halfwidth=10.0, min_chroma=None, max_chroma=None, chroma_floor=1.0, beta=1.0) -> Array:
    """Ask for a hue window and a chroma range in Lab units, with any lightness.

    The hue error is the distance in the a*, b* plane from the window, so it fades for nearly neutral colours; ``min_chroma`` keeps the colour away
    from grey.
    """
    a, b = jnp.asarray(Lab)[..., 1], jnp.asarray(Lab)[..., 2]
    chroma = hypot(a, b)
    total = jnp.zeros_like(chroma)
    if hue_deg is not None:
        h = jnp.asarray(hue_deg) * (np.pi / 180)
        along, across = a * jnp.cos(h) + b * jnp.sin(h), jnp.abs(b * jnp.cos(h) - a * jnp.sin(h))
        window = jnp.asarray(hue_halfwidth) * (np.pi / 180)
        outside = across * jnp.cos(window) - along * jnp.sin(window)  # signed distance to the nearer edge of the wedge
        total = total + _hinge(outside, beta) ** 2 * jnp.where(chroma > chroma_floor, 1.0, chroma / chroma_floor)
    if min_chroma is not None:
        total = total + _hinge(min_chroma - chroma, beta) ** 2
    if max_chroma is not None:
        total = total + _hinge(chroma - max_chroma, beta) ** 2
    return total


def luminous_target_loss(Y, *, target, mode="equal", beta=100.0) -> Array:
    """Squared error of the luminous reflectance (0 to 1): ``mode`` is ``"equal"``, ``"min"`` or ``"max"``."""
    Y = jnp.asarray(Y)
    if mode == "equal":
        return (Y - target) ** 2
    if mode == "min":
        return _hinge(target - Y, beta) ** 2
    if mode == "max":
        return _hinge(Y - target, beta) ** 2
    raise ValueError(f"mode must be 'equal', 'min' or 'max', got {mode!r}")


def pattern_invisibility_loss(Lab_a, Lab_b, *, metric="dE2000_squared") -> Array:
    """Squared difference between the coated and the etched area of a pattern (touch panels)."""
    return color_target_loss(Lab_a, Lab_b, metric=metric)


class _Data(NamedTuple):
    weights: ColorimetricWeights
    angle_weights: Any
    options: Any


def _color(obs, d, mode):
    return spectrum_to_color(getattr(obs, mode), d.weights)


def _mean(values, w):
    if w is None:
        return jnp.mean(values)
    w = jnp.asarray(w)
    return jnp.sum(w * values) / jnp.sum(w)


class _TargetFn(NamedTuple):
    mode: str
    metric: str

    def __call__(self, obs, d):
        target, tolerance = d.options
        loss = color_target_loss(_color(obs, d, self.mode).Lab, target, metric=self.metric, tolerance=tolerance)
        return _mean(loss, d.angle_weights)


class _HueFn(NamedTuple):
    mode: str

    def __call__(self, obs, d):
        return _mean(hue_chroma_loss(_color(obs, d, self.mode).Lab, **d.options), d.angle_weights)


class _LuminousFn(NamedTuple):
    mode: str
    kind: str

    def __call__(self, obs, d):
        return _mean(luminous_target_loss(_color(obs, d, self.mode).luminous, target=d.options, mode=self.kind), d.angle_weights)


def color_target_term(
    weights,
    target_Lab,
    *,
    mode="R",
    metric="dE2000_squared",
    tolerance=0.0,
    angle_weights=None,
    weight=1.0,
    index=None,
    name="color_target",
) -> Term:
    """:func:`color_target_loss` as a term for ``tmmax.optim.objective(terms, spectrum(...))``.

    The spectrum must be on ``weights.wavelengths``, or ``index=(angle_index, wl_index)`` picks that grid out of a union grid.
    """
    options = jnp.asarray(target_Lab, float), jnp.asarray(tolerance, float)
    return Term(_TargetFn(mode, metric), _Data(weights, angle_weights, options), weight, index=index, name=name)


def hue_chroma_term(
    weights,
    *,
    hue_deg=None,
    hue_halfwidth=10.0,
    min_chroma=None,
    max_chroma=None,
    mode="R",
    angle_weights=None,
    weight=1.0,
    index=None,
    name="hue",
) -> Term:
    """:func:`hue_chroma_loss` as a term."""
    options = {"hue_deg": hue_deg, "hue_halfwidth": hue_halfwidth, "min_chroma": min_chroma, "max_chroma": max_chroma}
    options = {k: jnp.asarray(v, float) for k, v in options.items() if v is not None}
    return Term(_HueFn(mode), _Data(weights, angle_weights, options), weight, index=index, name=name)


def luminous_term(weights, *, target, kind="equal", mode="R", angle_weights=None, weight=1.0, index=None, name="luminous") -> Term:
    """:func:`luminous_target_loss` as a term."""
    data = _Data(weights, angle_weights, jnp.asarray(target, float))
    return Term(_LuminousFn(mode, kind), data, weight, index=index, name=name)
