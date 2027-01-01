"""Is this result trustworthy? A second, cheap look at the same inputs as :func:`tmmax.spectrum`."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .api import solve_stack
from .core.diagnostics import Diagnostics, point_diagnostics
from .core.kz import normal_q
from .core.types import PolPair
from .materials import in_range
from .stack import Stack

__all__ = ["Diagnostics", "describe", "diagnostics", "flagged"]


@partial(jax.jit, static_argnames=("polarization",))
def diagnostics(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s") -> Diagnostics:
    """Fields with leading axes ``(n_angles, n_wl)``; see :class:`~tmmax.core.diagnostics.Diagnostics`. Pure.

    ``polarization`` is ``"s"`` or ``"p"``. ``describe`` turns the result into sentences.
    """
    if polarization not in ("s", "p"):
        raise ValueError(f"polarization must be 's' or 'p', got {polarization!r}")
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    thick = any(stack.incoherent)
    out, nk, x = solve_stack(stack, wl, angles, xi=xi, polarization=polarization, outputs=frozenset({"intensities"} if thick else {"rt"}))
    assert not isinstance(out, PolPair)
    known = jnp.stack([jnp.broadcast_to(in_range(m, wl), wl.shape) for m in stack.materials], -1)[:, stack.layout]
    loop = out.info.loop if thick else jnp.zeros((*out.R.shape, 1), out.R.dtype)

    def one(n, w, x_, R, T, ok, loop_):
        n = n.astype(jnp.result_type(n, x_, 1j))
        return point_diagnostics(n, normal_q(n, x_), x_, 2 * jnp.pi / w, stack.thickness, R, T, in_range=ok, loop=loop_)

    per_wl = jax.vmap(one, in_axes=(0, 0, 0, 0, 0, 0, 0))
    return jax.vmap(per_wl, in_axes=(None, None, 0, 0, 0, None, 0))(nk, wl, x, out.R, out.T, known, loop)


def flagged(d: Diagnostics) -> Array:
    """``(n_angles, n_wl)`` bool: do not trust the result here."""
    bad = d.evanescent_incidence | jnp.any(d.ambiguous_branch, -1) | d.gain_halfspace | jnp.any(d.out_of_range, -1)
    return bad | (d.incoherent_loop_gain >= 1) | (d.energy_residual > 1e3 * jnp.finfo(d.energy_residual.dtype).eps)


def describe(d: Diagnostics, *, wavelengths=None) -> list[str]:
    """What was found, in words (host side)."""
    wl = None if wavelengths is None else np.atleast_1d(np.asarray(wavelengths, float)) * 1e9

    def where(mask):
        mask = np.asarray(mask)
        columns = np.flatnonzero(mask.reshape(-1, mask.shape[-1]).any(0))
        if wl is None or not columns.size:
            return f"at {int(mask.sum())} points"
        return f"at {wl[columns].min():.0f} to {wl[columns].max():.0f} nm"

    out = []
    if np.asarray(d.evanescent_incidence).any():
        out.append(f"xi is above the incidence index, so R and T are undefined ({where(d.evanescent_incidence)})")
    for slot in np.flatnonzero(np.asarray(d.out_of_range).any((0, 1))):
        out.append(f"medium {slot}: the material table ends; the nearest value is used ({where(np.asarray(d.out_of_range)[..., slot])})")
    if np.asarray(d.gain_halfspace).any():
        out.append(f"an outer medium has gain; the direction of the outgoing wave is a convention ({where(d.gain_halfspace)})")
    elif np.asarray(d.ambiguous_branch).any():
        out.append("total reflection into a medium with a tiny gain: the sign of k decides the result; set k = 0")
    if np.asarray(d.lossy_incidence).any():
        out.append("the incidence medium absorbs, so R, T and A do not add up to 1")
    for layer in np.flatnonzero(np.asarray(d.opaque_layer).any((0, 1))):
        out.append(f"layer {layer} is opaque; T is 0 ({where(np.asarray(d.opaque_layer)[..., layer])})")
    if (np.asarray(d.incoherent_loop_gain) >= 1).any():
        out.append("an incoherent layer with gain is above its laser threshold; the result has no meaning")
    worst = float(np.max(np.asarray(d.energy_residual)))
    if worst > 1e3 * np.finfo(np.asarray(d.energy_residual).dtype).eps:
        out.append(f"a lossless stack loses {worst:.1e} of the energy to rounding; use float64")
    return out
