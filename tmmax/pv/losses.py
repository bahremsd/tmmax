"""Where the photons go: reflection, transmission, parasitic absorption, collected and uncollected current."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..fields import LayerAbsorption
from .photocurrent import Q, active_mask, band_currents, check_absorption, iqe_weights, photon_weights, to_mA_per_cm2

__all__ = ["CurrentLosses", "closure_error", "current_loss_breakdown", "loss_rows"]


class CurrentLosses(NamedTuple):
    """Current densities in A/m^2; leading axis ``n_angles``."""

    available: Array  # (n_angles,) all photons of the spectrum on this grid
    reflection: Array  # (n_angles,)
    transmission: Array  # (n_angles,) leaves through the exit medium
    parasitic: Array  # (n_angles, N) absorbed in inactive layers; 0 at active layers
    active: Array  # (n_angles, N) collected; 0 at inactive layers
    uncollected: Array  # (n_angles, N) absorbed in active layers but not collected (1 - iqe)


def current_loss_breakdown(absorption: LayerAbsorption, wavelengths, *, active_layers, spectrum=None, iqe=None):
    """Split the available photocurrent. The parts add up to ``available`` for a lossless incidence medium."""
    out = check_absorption(absorption)
    n_wl, n = out.A.shape[-2:]
    w = photon_weights(wavelengths, spectrum)
    mask = active_mask(active_layers, n)
    absorbed = band_currents(out.A, w)
    collected = band_currents(out.A, iqe_weights(w, iqe, n_wl)) * mask
    lost = band_currents(jnp.stack([out.R, out.T], axis=-1), w)
    return CurrentLosses(
        jnp.full(out.R.shape[:-1], Q * jnp.sum(w)),
        lost[..., 0],
        lost[..., 1],
        absorbed * (1 - mask),
        collected,
        absorbed * mask - collected,
    )


def closure_error(losses: CurrentLosses) -> Array:
    """``|sum of the parts - available| / available`` per angle."""
    parts = losses.reflection + losses.transmission + sum(x.sum(-1) for x in losses[3:])
    return jnp.abs(parts - losses.available) / losses.available


def loss_rows(losses: CurrentLosses, layer_names, *, angle_index: int = 0, unit: str = "mA/cm2") -> list[tuple[str, float]]:
    """Table for printing or plotting: ``[("reflection", 3.1), ("ITO (parasitic)", 0.8), ...]``, zeros left out."""
    if unit not in ("mA/cm2", "A/m2"):
        raise ValueError(f"unit must be 'mA/cm2' or 'A/m2', got {unit!r}")
    x = [np.asarray(to_mA_per_cm2(v) if unit == "mA/cm2" else v)[angle_index] for v in losses]
    if len(layer_names) != x[3].size:
        raise ValueError(f"layer_names needs {x[3].size} names, got {len(layer_names)}")
    rows = [("reflection", float(x[1])), ("transmission", float(x[2]))]
    for label, values in (("parasitic", x[3]), ("uncollected", x[5]), ("collected", x[4])):
        rows += [(f"{name} ({label})", float(v)) for name, v in zip(layer_names, values) if v > 0]
    return rows
