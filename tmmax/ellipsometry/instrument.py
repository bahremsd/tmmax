"""What an ellipsometer reports instead of the true Psi and Delta."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .conventions import wrap_delta
from .quantities import NCS, PsiDelta, psi_delta_from_ncs

__all__ = ["fold_delta_0_pi", "ncs_from_rae", "rae_fourier", "reported_psi_delta"]


def fold_delta_0_pi(delta) -> Array:
    """``|Delta|`` on the circle: an instrument that only sees ``cos(Delta)`` cannot tell the sign."""
    return jnp.abs(wrap_delta(delta, "-pi_pi"))


def rae_fourier(x: NCS, polarizer_angle) -> tuple[Array, Array]:
    """Fourier coefficients ``(alpha, beta)`` of a rotating analyser: signal ``1 + alpha cos 2A + beta sin 2A``."""
    c, s = jnp.cos(2 * jnp.asarray(polarizer_angle)), jnp.sin(2 * jnp.asarray(polarizer_angle))
    norm = 1 - x.N * c
    return (c - x.N) / norm, x.C * s / norm


def ncs_from_rae(alpha, beta, polarizer_angle) -> tuple[Array, Array]:
    """``(N, C)`` from rotating-analyser coefficients. Singular for a polarizer at 0 or 90 degrees."""
    c, s = jnp.cos(2 * jnp.asarray(polarizer_angle)), jnp.sin(2 * jnp.asarray(polarizer_angle))
    N = (c - alpha) / (1 - alpha * c)
    return N, beta * (1 - N * c) / s


def reported_psi_delta(x: NCS, *, instrument: str = "ideal") -> PsiDelta:
    """Psi and Delta as reported. ``"ideal"`` measures N, C and S; ``"rae"`` (rotating analyser) misses S.

    A rotating analyser folds Delta into ``[0, pi]`` and turns depolarization into a wrong Delta.
    """
    if instrument == "ideal":
        return psi_delta_from_ncs(x)
    if instrument == "rae":
        width = jnp.sqrt(jnp.maximum(1 - x.N**2, jnp.finfo(jnp.result_type(x.N)).tiny))
        return PsiDelta(0.5 * jnp.arccos(jnp.clip(x.N, -1, 1)), jnp.arccos(jnp.clip(x.C / width, -1, 1)))
    if instrument in ("rce", "pme"):
        raise NotImplementedError(f"{instrument!r}: the vendor conventions for depolarized light are not documented well enough; use N, C, S")
    raise ValueError(f"instrument must be 'ideal', 'rae', 'rce' or 'pme', got {instrument!r}")
