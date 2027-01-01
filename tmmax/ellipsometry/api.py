"""Ellipsometric quantities of a coherent stack."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
from jax import Array

from ..api import make_stack, spectrum
from ..stack import Stack
from .quantities import ncs, psi_delta, rho

__all__ = ["EllipsometryResult", "evaluate", "from_names"]


class EllipsometryResult(NamedTuple):
    """``(n_angles, n_wl)`` arrays; angles in radians."""

    psi: Array
    delta: Array
    N: Array
    C: Array
    S: Array
    rho: Array


@partial(jax.jit, static_argnames=("mode", "delta_range", "paired"))
def evaluate(stack: Stack, wavelengths, angles=None, *, xi=None, mode="reflection", delta_range="0_2pi", paired=False) -> EllipsometryResult:
    """Psi, Delta, N, C, S and rho in reflection or transmission. Pure.

    ``paired=True`` takes measured ``(wavelength_i, angle_i)`` pairs. A stack with thick layers has no complex amplitudes; use
    ``evaluate_incoherent`` for it.
    """
    if any(stack.incoherent):
        raise ValueError("this stack has incoherent layers; use tmmax.ellipsometry.evaluate_incoherent")
    pair = spectrum(stack, wavelengths, angles, xi=xi, polarization="both", paired=paired)
    a, x = psi_delta(pair, mode=mode, delta_range=delta_range), ncs(pair, mode=mode)
    return EllipsometryResult(a.psi, a.delta, x.N, x.C, x.S, rho(pair, mode=mode))


def from_names(layers, thickness, wavelengths, angles, *, database=None, mode="reflection", delta_range="0_2pi") -> EllipsometryResult:
    """:func:`evaluate` from layer names (edge function)."""
    stack = make_stack(layers, thickness, database=database)
    return evaluate(stack, wavelengths, angles, mode=mode, delta_range=delta_range)
