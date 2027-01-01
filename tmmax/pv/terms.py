"""Photocurrent objectives as ``(fn, data)`` terms for optimisers.

``params`` is the vector of the free thicknesses in metres. Spectra, weights and indices live in the data, so a new light
source or absorber table of the same shape does not recompile.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..api import tabulate
from ..fields import layer_absorption
from ..optim.terms import Term
from ..stack import Stack
from .photocurrent import active_mask, jsc, photon_weights
from .tandem import smooth_min, subcell_currents_from_weights, subcell_masks

__all__ = ["JscData", "jsc_term", "tandem_term"]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["stack", "wavelengths", "angle", "weights", "masks", "free_idx", "tau"],
    meta_fields=["polarization"],
)
@dataclass(frozen=True, eq=False)
class JscData:
    """Everything a photocurrent term needs besides the free thicknesses."""

    stack: Stack  # tabulated on ``wavelengths``; its thickness holds the fixed layers
    wavelengths: Array
    angle: Array
    weights: Array  # photon weights times iqe
    masks: Array  # (N,) or (n_sub, N)
    free_idx: Array  # (n_free,) int32
    tau: Any = 0.0
    polarization: str = "u"


def _absorption(params, d: JscData):
    stack = d.stack.with_thickness(d.stack.thickness.at[d.free_idx].set(params))
    return layer_absorption(stack, d.wavelengths, d.angle[None], polarization=d.polarization).A


def _jsc_fn(params, d: JscData):
    return jsc(_absorption(params, d), d.weights, d.masks)[0]


def _tandem_fn(params, d: JscData):
    return smooth_min(subcell_currents_from_weights(_absorption(params, d), d.weights, d.masks), d.tau)[0]


def _data(stack, wavelengths, masks, free_layers, spectrum, angle, polarization, iqe, tau=0.0):
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    w = photon_weights(wl, spectrum, dtype=stack.thickness.dtype)
    w = w if iqe is None else w * jnp.asarray(iqe, w.dtype)
    free = jnp.asarray(free_layers, jnp.int32)
    if int(free.min()) < 0 or int(free.max()) >= stack.n_layers:
        raise ValueError(f"free_layers must be indices 0..{stack.n_layers - 1}, got {tuple(free_layers)}")
    return JscData(tabulate(stack, wl), wl, jnp.asarray(angle, wl.dtype), w, masks, free, tau, polarization)


def jsc_term(stack: Stack, wavelengths, *, active_layers, free_layers, spectrum=None, angle=0.0, polarization="u", iqe=None) -> Term:
    """Term whose ``fn(params, data)`` is Jsc in A/m^2 (maximise it). ``params`` are the thicknesses of ``free_layers``."""
    masks = active_mask(active_layers, stack.n_layers)
    data = _data(stack, wavelengths, masks, free_layers, spectrum, angle, polarization, iqe)
    return Term(_jsc_fn, data, needs=frozenset({"amplitudes"}), name="jsc")


def tandem_term(stack: Stack, wavelengths, *, subcells, free_layers, spectrum=None, angle=0.0, polarization="u", tau=1.0, iqe=None) -> Term:
    """Term whose ``fn(params, data)`` is the soft minimum of the subcell currents in A/m^2 (maximise it)."""
    masks = subcell_masks(subcells, stack.n_layers)
    data = _data(stack, wavelengths, masks, free_layers, spectrum, angle, polarization, iqe, tau)
    return Term(_tandem_fn, data, needs=frozenset({"amplitudes"}), name="tandem")
