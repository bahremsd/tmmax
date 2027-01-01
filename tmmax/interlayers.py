"""Roughness and intermixing as thin mixed layers, the usual picture in ellipsometry. They change phase and reflectance but scatter no light."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .materials import Mixture, mixture, porous
from .stack import Stack

__all__ = ["graded_interface", "insert_layers", "intermix_layer", "roughness_layer", "void_fraction", "with_roughness"]


def roughness_layer(material, *, ambient=None, void_fraction=0.5, model="bruggeman") -> Mixture:
    """Half material, half ambient: the common model of a rough surface. ``ambient=None`` is vacuum."""
    if ambient is None:
        return porous(material, void_fraction, model=model)
    f = jnp.asarray(void_fraction, jnp.result_type(float))
    return mixture((material, ambient), jnp.stack([1 - f, f]), model=model)


def intermix_layer(a, b, *, fraction=0.5, model="bruggeman") -> Mixture:
    """A mixture with the volume fraction ``fraction`` of ``b``."""
    return roughness_layer(a, ambient=b, void_fraction=fraction, model=model)


def void_fraction(layer: Mixture) -> Array:
    """Volume fraction of the last component."""
    return layer.fractions[-1] / jnp.sum(layer.fractions)


def graded_interface(a, b, *, sigma, n_sublayers: int, width_in_sigma=3.0, model="bruggeman") -> tuple[tuple, Array]:
    """``(materials, thickness)`` of ``n_sublayers`` slices for an error-function interface with rms width ``sigma`` in metres."""
    x = (jnp.arange(n_sublayers) + 0.5) / n_sublayers * 2 - 1
    f = 0.5 * (1 + jax.scipy.special.erf(x * width_in_sigma / np.sqrt(2)))
    materials = tuple(intermix_layer(a, b, fraction=f[k], model=model) for k in range(n_sublayers))
    return materials, jnp.full(n_sublayers, 2 * width_in_sigma / n_sublayers) * sigma


def insert_layers(stack: Stack, position: int, materials: Sequence, thickness) -> Stack:
    """Put coherent layers in front of layer ``position`` (0 = on top, ``stack.n_layers`` = next to the exit medium). ``position`` is static. Pure."""
    if not 0 <= position <= stack.n_layers:
        raise ValueError(f"position must be 0 to {stack.n_layers}, got {position}")
    k, m = len(materials), len(stack.materials)
    thickness = jnp.broadcast_to(jnp.asarray(thickness, stack.thickness.dtype), (k,))
    new = jnp.arange(m, m + k, dtype=stack.layout.dtype)
    flags = stack.incoherent and stack.incoherent[:position] + (False,) * k + stack.incoherent[position:]
    return Stack(
        (*stack.materials, *materials),
        jnp.concatenate([stack.layout[: position + 1], new, stack.layout[position + 1 :]]),
        jnp.concatenate([stack.thickness[:position], thickness, stack.thickness[position:]]),
        flags,
    )


def with_roughness(stack: Stack, thickness, *, void_fraction=0.5, model="bruggeman") -> Stack:
    """Add a rough top surface: a layer of the given thickness that mixes the first layer with the incidence medium."""
    layout = np.asarray(stack.layout)
    rough = roughness_layer(stack.materials[layout[1]], ambient=stack.materials[layout[0]], void_fraction=void_fraction, model=model)
    return insert_layers(stack, 0, (rough,), thickness)
