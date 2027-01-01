"""Media with optical gain: ``k < 0`` amplifies.

A gain layer inside a stack is fine. A gain medium in front of the stack is not supported, and behind the stack the direction of the outgoing wave is a
convention (see ``tmmax.diagnostics``). These are linear, below-threshold results: above the laser threshold they have no meaning.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ...materials import in_range, nk
from ...materials.models import register_model
from ...materials.types import MaterialMeta
from ...stack import Stack
from ...validate import GAIN_NOISE
from .threshold import ThresholdResult, cold_cavity_resonances, lasing_threshold

__all__ = [
    "GainMedium",
    "ThresholdResult",
    "check_gain_placement",
    "cold_cavity_resonances",
    "gain_from_k",
    "k_from_gain",
    "lasing_threshold",
    "with_gain",
]


def k_from_gain(g, wavelength) -> Array:
    """Extinction coefficient of an intensity gain ``g`` in 1/m; negative for gain."""
    return -jnp.asarray(g) * wavelength / (4 * np.pi)


def gain_from_k(k, wavelength) -> Array:
    """Intensity gain in 1/m, positive for ``k < 0``."""
    return -4 * np.pi * jnp.asarray(k) / wavelength


@register_model
class GainMedium:
    """A host material plus a wavelength-independent gain ``g_per_m``."""

    host: Any
    g_per_m: ArrayLike
    meta: MaterialMeta = MaterialMeta("gain medium", allow_gain=True)


@nk.register
def _(m: GainMedium, wavelength_m):
    return nk(m.host, wavelength_m) + 1j * k_from_gain(m.g_per_m, wavelength_m)


@in_range.register
def _(m: GainMedium, wavelength_m):
    return in_range(m.host, wavelength_m)


def with_gain(host, g_per_m) -> GainMedium:
    """Add an intensity gain in 1/m to a material (``1e4`` is 100 per cm)."""
    return GainMedium(host=host, g_per_m=g_per_m)


def check_gain_placement(stack: Stack, wavelengths) -> None:
    """Raise if a gain medium is in front of the stack, or behind it without ``allow_gain`` in its meta data (host side)."""
    wl, layout = jnp.atleast_1d(jnp.asarray(wavelengths)), np.asarray(stack.layout)
    for slot, name in ((0, "incidence"), (-1, "exit")):
        m = stack.materials[layout[slot]]
        if (np.asarray(nk(m, wl)).imag < -GAIN_NOISE).any():
            allowed = getattr(getattr(m, "meta", None), "allow_gain", False)
            if slot == 0 or not allowed:
                raise ValueError(f"the {name} medium has gain; put the gain medium into a layer")
