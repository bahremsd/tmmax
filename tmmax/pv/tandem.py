"""Two-terminal tandem and multi-junction cells: currents of the subcells and their matching."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..fields import LayerAbsorption
from ..optim.terms import smooth_min as _soft_min
from .photocurrent import Q, check_absorption, photon_weights

__all__ = [
    "current_mismatch",
    "smooth_min",
    "subcell_currents",
    "subcell_currents_from_weights",
    "subcell_masks",
    "two_terminal_current",
]


def subcell_masks(subcells, n_layers: int, *, include_exit: bool = False) -> Array:
    """0/1 masks ``(n_sub, N)`` from inner-layer indices per subcell, top subcell first.

    ``include_exit=True`` adds a pseudo-layer ``N`` for the light that enters the exit medium (a wafer as absorber).
    """
    size = n_layers + bool(include_exit)
    masks = np.zeros((len(subcells), size))
    for i, layers in enumerate(subcells):
        for j in (layers,) if isinstance(layers, int) else layers:
            if not 0 <= j < size:
                raise ValueError(f"layer index {j} of subcell {i} is outside 0..{size - 1}")
            masks[i, j] = 1
    if (masks.sum(0) > 1).any() or (masks.sum(1) == 0).any():
        raise ValueError("every subcell needs at least one layer and no layer may belong to two subcells")
    return jnp.asarray(masks, jnp.result_type(float))


def subcell_currents_from_weights(A, w, masks) -> Array:
    """Pure kernel: ``A (n_angles, n_wl, N)``, ``w (n_wl,)`` or ``(n_sub, n_wl)`` give ``(n_angles, n_sub)`` in A/m^2."""
    w = jnp.broadcast_to(w, (masks.shape[0], jnp.shape(w)[-1]))
    return Q * jnp.einsum("...wk,sw,sk->...s", A, w, masks)


def subcell_currents(absorption: LayerAbsorption, wavelengths, *, subcells, spectrum=None, iqe=None, include_exit: bool = False) -> Array:
    """Current density of every subcell, ``(n_angles, n_sub)`` in A/m^2. ``iqe``: scalar, ``(n_wl,)`` or ``(n_sub, n_wl)``."""
    out = check_absorption(absorption)
    A = jnp.concatenate([out.A, out.T[..., None]], axis=-1) if include_exit else out.A
    masks = subcell_masks(subcells, out.A.shape[-1], include_exit=include_exit)
    w = photon_weights(wavelengths, spectrum)
    if iqe is not None:
        w = w * jnp.asarray(iqe, w.dtype)
    return subcell_currents_from_weights(A, w, masks)


def smooth_min(x, tau, *, axis=-1) -> Array:
    """Soft minimum with width ``tau`` in the unit of ``x``: between ``min - tau log(n)`` and ``min``. ``tau=0`` is ``min``."""
    if isinstance(tau, (int, float)) and tau == 0:
        return jnp.min(x, axis=axis)
    return _soft_min(x, 1 / tau, axis)


def two_terminal_current(j_subcells, *, smoothness=0.0) -> Array:
    """Current of a series-connected stack: the smallest subcell current. ``smoothness`` in A/m^2 softens the kink."""
    return smooth_min(jnp.asarray(j_subcells), smoothness)


def current_mismatch(j_subcells) -> Array:
    """``(max - min) / mean`` over the subcells: 0 for a matched tandem."""
    j = jnp.asarray(j_subcells)
    return (jnp.max(j, -1) - jnp.min(j, -1)) / jnp.mean(j, -1)
