"""Designs whose number of layers changes while the array shapes stay the same.

Used layers come first, in the order of the stack; free places at the end have zero thickness and the material of the exit medium, which changes
nothing in the optics.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import make_stack
from ..batch import pad_stack
from ..materials import nk
from ..stack import Stack

__all__ = [
    "Design",
    "can_insert",
    "check_design",
    "compact",
    "design_from_lists",
    "design_from_stack",
    "grow",
    "insert_layer",
    "merge_adjacent",
    "n_layers",
    "pad",
    "remove_thin",
    "reverse",
    "to_lists",
    "total_optical_thickness",
    "total_thickness",
]


class Design(NamedTuple):
    """A coherent stack with ``n_max`` places and a mask of the used ones."""

    stack: Stack
    active: Array  # (n_max,) bool


def _with(design, layout_inner, thickness, active) -> Design:
    s = design.stack
    exit_medium = s.layout[-1]
    layout_inner = jnp.where(active, layout_inner, exit_medium)
    layout = jnp.concatenate([s.layout[:1], layout_inner, s.layout[-1:]]).astype(jnp.int32)
    return Design(Stack(s.materials, layout, jnp.where(active, thickness, 0), ()), active)


def design_from_stack(stack: Stack, *, n_max: int | None = None) -> Design:
    """Wrap a coherent stack and add places up to ``n_max``. Layers of zero thickness count as free places."""
    if any(stack.incoherent):
        raise ValueError("a design holds coherent layers only; keep the thick substrate as the exit medium")
    n = stack.n_layers if n_max is None else n_max
    padded = pad_stack(Stack(stack.materials, stack.layout, stack.thickness, ()), n)
    return compact(Design(padded, padded.thickness > 0))


def design_from_lists(material_list, thickness_list, *, n_max=None, database=None) -> Design:
    """From the lists of the 1.x function ``tmm()`` (host side)."""
    return design_from_stack(make_stack(material_list, thickness_list, database=database), n_max=n_max)


def to_lists(design: Design, names=None) -> tuple[list, np.ndarray]:
    """``(material_list, thickness_list)`` of the used layers (host side). ``names`` go with ``stack.materials``."""
    s, used = design.stack, np.asarray(design.active)
    names = [m.meta.name for m in s.materials] if names is None else list(names)
    layout = np.asarray(s.layout)
    inner = [names[i] for i, a in zip(layout[1:-1], used) if a]
    return [names[layout[0]], *inner, names[layout[-1]]], np.asarray(s.thickness, float)[used]


def pad(design: Design, n_max: int) -> Design:
    """Add free places. ``n_max`` is static."""
    stack = pad_stack(design.stack, n_max)
    extra = n_max - design.active.shape[0]
    return Design(stack, jnp.concatenate([design.active, jnp.zeros(extra, bool)]))


def compact(design: Design) -> Design:
    """Move the used layers to the front and keep their order. Pure."""
    order = jnp.argsort(~design.active, stable=True)
    s = design.stack
    return _with(design, s.layout[1:-1][order], s.thickness[order], design.active[order])


def merge_adjacent(design: Design) -> Design:
    """Join neighbouring layers of one material. Pure."""
    design = compact(design)
    ids, d, active = design.stack.layout[1:-1], design.stack.thickness, design.active
    n = d.shape[0]
    first = active & jnp.concatenate([jnp.ones(1, bool), ids[1:] != ids[:-1]])
    group = jnp.where(active, jnp.cumsum(first) - 1, n - 1)
    joined = jax.ops.segment_sum(jnp.where(active, d, 0), group, num_segments=n)
    layout = jnp.zeros(n, ids.dtype).at[jnp.where(first, group, n)].set(ids, mode="drop")
    return _with(design, layout, joined, jnp.arange(n) < jnp.sum(first))


def remove_thin(design: Design, d_min) -> Design:
    """Drop layers up to ``d_min`` metres, then merge the neighbours. Pure."""
    return merge_adjacent(design._replace(active=design.active & (design.stack.thickness > d_min)))


def can_insert(design: Design, count: int = 1) -> Array:
    """Is there room for ``count`` more insertions? One insertion inside a layer needs two places."""
    return n_layers(design) + 2 * count <= design.active.shape[0]


def insert_layer(design: Design, layer, frac, material, thickness=0.0) -> Design:
    """Put a layer of material number ``material`` into layer ``layer`` at the relative depth ``frac``. Pure.

    ``layer=-1`` puts it on top of the stack. The two parts of a split layer keep the total thickness. Check :func:`can_insert` first: layers beyond
    the last place are lost.
    """
    ids, d = design.stack.layout[1:-1], design.stack.thickness
    n = d.shape[0]
    here = jnp.arange(n) == layer
    frac = jnp.asarray(frac, d.dtype)
    above, below = jnp.where(here, frac, 1) * d, jnp.where(here, 1 - frac, 0) * d
    new = jnp.where(here, thickness, 0).astype(d.dtype)
    thick = jnp.concatenate([jnp.asarray([thickness], d.dtype), jnp.stack([above, new, below], 1).ravel()])
    kinds = jnp.concatenate([jnp.asarray([material], ids.dtype), jnp.stack([ids, jnp.full(n, material, ids.dtype), ids], 1).ravel()])
    on_top = jnp.asarray(layer) < 0
    used = jnp.stack([design.active & (above > 0), here & design.active, here & design.active & (below > 0)], 1).ravel()
    used = jnp.concatenate([on_top[None], used])
    order = jnp.argsort(~used, stable=True)[:n]
    return _with(design, kinds[order], thick[order], used[order])


def grow(design: Design) -> Design:
    """Double the number of places (host side; the next calculation compiles again)."""
    return pad(design, 2 * design.active.shape[0])


def reverse(design: Design) -> Design:
    """Turn the order of the layers around; the outer media stay. Pure."""
    s = design.stack
    return compact(
        Design(Stack(s.materials, jnp.concatenate([s.layout[:1], s.layout[1:-1][::-1], s.layout[-1:]]), s.thickness[::-1], ()), design.active[::-1])
    )


def n_layers(design: Design) -> Array:
    """Number of used layers."""
    return jnp.sum(design.active)


def total_thickness(design: Design) -> Array:
    """Sum of the thicknesses in metres."""
    return jnp.sum(jnp.where(design.active, design.stack.thickness, 0))


def total_optical_thickness(design: Design, wavelength0) -> Array:
    """Sum of ``Re(n) d`` in metres at ``wavelength0``."""
    s = design.stack
    n = jnp.stack([jnp.real(nk(m, jnp.asarray(wavelength0, s.thickness.dtype))) for m in s.materials])
    return jnp.sum(jnp.where(design.active, n[s.layout[1:-1]] * s.thickness, 0))


def check_design(design: Design) -> None:
    """Raise if a design breaks the rules at the top of this module (host side)."""
    used, d, layout = np.asarray(design.active), np.asarray(design.stack.thickness), np.asarray(design.stack.layout)
    if any(design.stack.incoherent):
        raise ValueError("a design holds coherent layers only")
    if (np.diff(used.astype(int)) > 0).any():
        raise ValueError("a free place stands before a used layer; call compact()")
    if d[~used].any() or (layout[1:-1][~used] != layout[-1]).any():
        raise ValueError("free places need zero thickness and the material of the exit medium; call compact()")
    if (d < 0).any() or not np.isfinite(d).all():
        raise ValueError("thicknesses must be finite and not negative")
