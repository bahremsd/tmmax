"""Colour against thickness and angle."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax import Array, lax

from ..api import tabulate
from ..stack import Stack
from .stack_color import ColorResult, color_of
from .weights import ColorimetricWeights

__all__ = [
    "ColorChart",
    "chart_trajectory",
    "color_map_from_thickness_field",
    "color_map_two_layers",
    "color_vs_thickness",
    "color_vs_thickness_and_angle",
]


class ColorChart(NamedTuple):
    """``axes`` of the chart and a ``ColorResult`` whose fields lead with those axes."""

    axes: tuple
    color: ColorResult


@partial(jax.jit, static_argnames=("chunk_size", "options"))
def _evaluate(stack, weights, rows, angle, chunk_size, options):
    f = lambda d: color_of(stack.with_thickness(d), weights, angle=angle, **dict(options))  # noqa: E731
    return jax.vmap(f)(rows) if chunk_size is None else lax.map(f, rows, batch_size=chunk_size)


def _run(stack, weights, rows, angle, chunk_size, color_kw):
    color_kw.setdefault("polarization", "u")
    if color_kw["polarization"] == "both":
        raise ValueError("a chart shows one polarization: 's', 'p' or 'u'")
    options = tuple(sorted(color_kw.items()))
    return _evaluate(tabulate(stack, weights.wavelengths), weights, rows, angle, chunk_size, options)


def _with_layers(stack: Stack, layers, columns):
    d = jnp.asarray(stack.thickness)
    rows = jnp.broadcast_to(d, (*columns[0].shape, d.shape[0]))
    for layer, values in zip(layers, columns):
        if not 0 <= layer < d.shape[0]:
            raise ValueError(f"layer {layer} does not exist; the stack has {d.shape[0]} layers, counted from 0")
        rows = rows.at[..., layer].set(values)
    return rows


def color_vs_thickness(stack: Stack, weights: ColorimetricWeights, layer: int, thicknesses, *, angle=0.0, chunk_size=None, **color_kw) -> ColorChart:
    """Colour while one layer grows. ``thicknesses (n,)`` in metres; ``color_kw`` goes to :func:`color_of`."""
    t = jnp.atleast_1d(jnp.asarray(thicknesses))
    return ColorChart((t,), _run(stack, weights, _with_layers(stack, (layer,), (t,)), angle, chunk_size, color_kw))


def color_map_two_layers(
    stack: Stack, weights: ColorimetricWeights, layers: Sequence[int], grid_a, grid_b, *, angle=0.0, chunk_size=None, **color_kw
) -> ColorChart:
    """Colour over the thicknesses of two layers, fields ``(n_a, n_b, 3)``."""
    a, b = jnp.asarray(grid_a), jnp.asarray(grid_b)
    mesh = jnp.meshgrid(a, b, indexing="ij")
    rows = _with_layers(stack, layers, mesh).reshape(-1, stack.n_layers)
    out = _run(stack, weights, rows, angle, chunk_size, color_kw)
    return ColorChart((a, b), jax.tree_util.tree_map(lambda x: x.reshape(a.size, b.size, *x.shape[1:]), out))


def color_vs_thickness_and_angle(
    stack: Stack, weights: ColorimetricWeights, layer: int, thicknesses, angles, *, chunk_size=None, **color_kw
) -> ColorChart:
    """Colour over thickness and angle, fields ``(n_d, n_angles, 3)``."""
    t, angles = jnp.atleast_1d(jnp.asarray(thicknesses)), jnp.atleast_1d(jnp.asarray(angles))
    return ColorChart((t, angles), _run(stack, weights, _with_layers(stack, (layer,), (t,)), angles, chunk_size, color_kw))


def color_map_from_thickness_field(stack: Stack, weights: ColorimetricWeights, field, *, angle=0.0, chunk_size=None, **color_kw) -> ColorChart:
    """The picture of a part with the measured or simulated thicknesses ``field (H, W, N)``, for example an oil film or a lens edge."""
    field = jnp.asarray(field)
    h, w, n = field.shape
    if n != stack.n_layers:
        raise ValueError(f"field has {n} layers on its last axis but the stack has {stack.n_layers}")
    out = _run(stack, weights, field.reshape(-1, n), angle, chunk_size, color_kw)
    return ColorChart((jnp.arange(h), jnp.arange(w)), jax.tree_util.tree_map(lambda x: x.reshape(h, w, *x.shape[1:]), out))


def chart_trajectory(chart: ColorChart, kind: str = "ab") -> Array:
    """Points for a plot: ``"ab"`` gives ``(a*, b*)``, ``"xy"`` the chromaticity."""
    if kind == "ab":
        return chart.color.Lab[..., 1:]
    if kind == "xy":
        return chart.color.xyY[..., :2]
    raise ValueError(f"kind must be 'ab' or 'xy', got {kind!r}")
