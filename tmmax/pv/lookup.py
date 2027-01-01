"""Angular lookup tables of a flat stack for ray tracers."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..fields import layer_absorption
from ..stack import Stack

__all__ = ["LUT", "lookup_table", "reversed_stack"]


class LUT(NamedTuple):
    """Probabilities to reflect, transmit and be absorbed. The layer axis keeps the order of the original stack."""

    wavelength: Array  # (n_wl,) metres
    angle: Array  # (n_angle,) radians, in the medium the light comes from
    side: Array  # (n_side,) +1 = light from the incidence side, -1 = from the exit side
    pol: tuple[str, ...]
    R: Array  # (n_side, n_pol, n_angle, n_wl)
    T: Array
    A: Array  # (n_side, n_pol, n_angle, n_wl, N)


def reversed_stack(stack: Stack) -> Stack:
    """The same stack seen from the exit side."""
    return Stack(stack.materials, stack.layout[::-1], stack.thickness[::-1], stack.incoherent[::-1])


def lookup_table(stack: Stack, wavelengths, angles, *, sides=(1, -1), polarization="both") -> LUT:
    """Tabulate R, T and layer absorption for rays from both sides. The medium of each side must be lossless."""
    pols = ("s", "p") if polarization == "both" else (polarization,)
    rows = []
    for side in sides:
        if side not in (1, -1):
            raise ValueError(f"sides must hold +1 and -1, got {side!r}")
        solved = [layer_absorption(stack if side == 1 else reversed_stack(stack), wavelengths, angles, polarization=p) for p in pols]
        A = jnp.stack([x.A for x in solved])
        rows.append((jnp.stack([x.R for x in solved]), jnp.stack([x.T for x in solved]), A if side == 1 else A[..., ::-1]))
    R, T, A = (jnp.stack(x) for x in zip(*rows))
    wl, theta = jnp.atleast_1d(jnp.asarray(wavelengths)), jnp.atleast_1d(jnp.asarray(angles))
    return LUT(wl, theta, jnp.asarray(sides), pols, R, T, A)
