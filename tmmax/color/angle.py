"""How much the colour changes with the viewing angle."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..optim import smooth_max
from ..stack import Stack
from ._safe import safe_sqrt, wrap_deg
from .difference import metric_fn
from .stack_color import color_of
from .weights import ColorimetricWeights

__all__ = ["AngleColorReport", "angle_color_stability", "lab_angle_derivative"]


class AngleColorReport(NamedTuple):
    """Colour along the angles, compared with the reference angle."""

    angles: Array
    Lab: Array  # (n_angles, 3)
    dE_vs_reference: Array  # (n_angles,)
    max_dE: Array
    dab: Array  # (n_angles, 2)
    hue_shift: Array  # degrees; 0 where a colour is nearly neutral
    chroma: Array
    travel: Array  # length of the path in Lab


@partial(jax.jit, static_argnames=("metric", "polarization", "side", "mode", "reference_index"))
def angle_color_stability(
    stack: Stack,
    weights: ColorimetricWeights,
    angles,
    *,
    metric="dE2000",
    polarization="u",
    side="front",
    mode="R",
    reference_index: int = 0,
    chroma_floor=1.0,
    smooth_max_beta=None,
) -> AngleColorReport:
    """Colour differences against ``angles[reference_index]``. Pure.

    ``metric`` is ``"dE76"``, ``"dE94"``, ``"dE2000"`` or ``"dECMC"``. ``smooth_max_beta`` replaces the maximum by a smooth one for optimisation.
    """
    angles = jnp.atleast_1d(jnp.asarray(angles))
    out = color_of(stack, weights, angle=angles, polarization=polarization, side=side, mode=mode)
    ref = out.Lab[reference_index]
    dE = metric_fn(metric)(ref, out.Lab)
    top = jnp.max(dE) if smooth_max_beta is None else smooth_max(dE, smooth_max_beta)
    chroma, hue = out.LCh[..., 1], out.LCh[..., 2]
    coloured = (chroma > chroma_floor) & (chroma[reference_index] > chroma_floor)
    steps = safe_sqrt(jnp.sum(jnp.diff(out.Lab, axis=0) ** 2, -1))
    return AngleColorReport(
        angles,
        out.Lab,
        dE,
        top,
        out.Lab[..., 1:] - ref[1:],
        jnp.where(coloured, wrap_deg(hue - hue[reference_index]), 0),
        chroma,
        jnp.sum(steps),
    )


def lab_angle_derivative(stack: Stack, weights: ColorimetricWeights, angles, **color_kw) -> Array:
    """``d Lab / d angle`` per radian, ``(n_angles, 3)``. Pure."""
    angles = jnp.atleast_1d(jnp.asarray(angles))
    f = lambda a: color_of(stack, weights, angle=a, **color_kw).Lab  # noqa: E731
    return jax.jvp(f, (angles,), (jnp.ones_like(angles),))[1]
