"""Many stacks in one compiled call."""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .api import spectrum
from .core.batch import check_chunk_size
from .core.batch import suggest_chunk_size as points_per_chunk
from .core.types import PolPair, Spectrum
from .materials import constant, is_material
from .stack import Stack

__all__ = [
    "batch_stacks",
    "default_in_axes",
    "map_stacks",
    "pad_stack",
    "random_stacks",
    "spectrum_batch",
    "suggest_chunk_size",
]


def default_in_axes(stack: Stack) -> Stack:
    """Map over thickness ``(S, N)`` and, if it has two axes, layout ``(S, N+2)``; share everything else."""
    none = jax.tree_util.tree_map(lambda _: None, stack)
    return dataclasses.replace(none, thickness=0 if jnp.ndim(stack.thickness) == 2 else None, layout=0 if jnp.ndim(stack.layout) == 2 else None)


def map_stacks(fn, stack: Stack, *args, in_axes=None, chunk_size: int | None = None, remat: bool = False):
    """``fn(stack_i, *args)`` for every stack of a batch. Pure.

    ``in_axes`` is a ``Stack`` of 0 and ``None`` that says which leaves have a leading batch axis; the default maps thickness and
    layout. ``args`` are shared. ``chunk_size`` stacks are solved at once, to bound the memory; ``remat`` recomputes instead of storing in
    the backward pass.
    """
    check_chunk_size(chunk_size)
    axes = default_in_axes(stack) if in_axes is None else in_axes
    leaves, treedef = jax.tree_util.tree_flatten(stack)
    flags = [a == 0 for a in treedef.flatten_up_to(axes)]  # type: ignore[attr-defined]
    if not any(flags):
        raise ValueError("no leaf of the stack has a batch axis; give thickness the shape (S, N)")
    mapped = [x for x, f in zip(leaves, flags) if f]

    def one(row, shared, args):
        row, shared = iter(row), iter(shared)
        return fn(treedef.unflatten([next(row) if f else next(shared) for f in flags]), *args)

    shared = [x for x, f in zip(leaves, flags) if not f]
    one = jax.checkpoint(one) if remat else one
    if chunk_size is None:
        return jax.vmap(lambda row: one(row, shared, args))(mapped)
    return lax.map(lambda row: one(row, shared, args), mapped, batch_size=chunk_size)


@partial(jax.jit, static_argnames=("polarization", "chunk_size", "remat"))
def _spectrum_batch(stack, wavelengths, angles, xi, axes, polarization, chunk_size, remat):
    def solve(s, wl, th, x):
        return spectrum(s, wl, th, xi=x, polarization=polarization)

    return map_stacks(solve, stack, wavelengths, angles, xi, in_axes=axes, chunk_size=chunk_size, remat=remat)


def spectrum_batch(
    stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s", in_axes=None, chunk_size=None, remat=False
) -> Spectrum | PolPair:
    """:func:`tmmax.spectrum` for a batch of stacks; every leaf gets a leading axis ``S``.

    All stacks share the ``materials`` tuple and the ``incoherent`` pattern. ``layout`` is data, so a new choice of materials does not
    compile again. Build a batch with :func:`batch_stacks`, :func:`random_stacks` or ``stack.with_thickness(array (S, N))``.
    """
    if in_axes is None:
        return _spectrum_batch(stack, wavelengths, angles, xi, None, polarization, chunk_size, remat)
    solve = lambda s, wl, th, x: spectrum(s, wl, th, xi=x, polarization=polarization)  # noqa: E731
    return map_stacks(solve, stack, wavelengths, angles, xi, in_axes=in_axes, chunk_size=chunk_size, remat=remat)


def pad_stack(stack: Stack, n_layers: int) -> Stack:
    """Add layers of zero thickness made of the exit medium. They reflect exactly 0 and transmit exactly 1. ``n_layers`` is static."""
    extra = n_layers - stack.n_layers
    if extra < 0:
        raise ValueError(f"cannot pad a stack of {stack.n_layers} layers to {n_layers}")
    exit_medium = stack.layout[..., -1:]
    layout = jnp.concatenate([stack.layout, jnp.repeat(exit_medium, extra, axis=-1)], axis=-1)
    thickness = jnp.asarray(stack.thickness)
    zeros = jnp.zeros((*thickness.shape[:-1], extra), thickness.dtype)
    flags = stack.incoherent + (False,) * extra if stack.incoherent else ()
    return dataclasses.replace(stack, layout=layout, thickness=jnp.concatenate([thickness, zeros], -1), incoherent=flags)


def _fingerprint(material):
    leaves, treedef = jax.tree_util.tree_flatten(material)
    return treedef, tuple((np.shape(x), np.asarray(x).tobytes()) for x in leaves)


def batch_stacks(stacks: Sequence[Stack]) -> Stack:
    """Join stacks of different length into one batch (host side): materials are merged and short stacks are padded."""
    if not stacks:
        raise ValueError("batch_stacks needs at least one stack")
    if len({s.incoherent for s in stacks if s.incoherent}) > 1 or any(s.incoherent != stacks[0].incoherent for s in stacks):
        raise ValueError("all stacks of a batch need the same incoherent pattern")
    materials: list = []
    seen: dict = {}
    layouts, thickness = [], []
    n = max(s.n_layers for s in stacks)
    for s in stacks:
        index = []
        for m in s.materials:
            key = _fingerprint(m)
            if key not in seen:
                seen[key] = len(materials)
                materials.append(m)
            index.append(seen[key])
        padded = pad_stack(s, n)
        layouts.append(np.asarray(index, np.int32)[np.asarray(padded.layout)])
        thickness.append(padded.thickness)
    if stacks[0].incoherent and any(s.n_layers != n for s in stacks):
        raise ValueError("stacks with incoherent layers must all have the same number of layers")
    return Stack(tuple(materials), jnp.asarray(np.stack(layouts), jnp.int32), jnp.stack(thickness), stacks[0].incoherent)


def suggest_chunk_size(n_layers: int, n_angles: int, n_wl: int, *, budget_bytes=2**30, dtype=jnp.float32, grad=False) -> int:
    """How many stacks fit into ``budget_bytes`` at once (rough)."""
    return max(1, points_per_chunk(budget_bytes, n_layers, dtype, grad) // max(1, n_angles * n_wl))


@partial(jax.jit, static_argnames=("n_stacks", "n_layers", "ambient", "substrate", "allow_repeats", "distribution"))
def _random(key, n_stacks, n_layers, candidates, limits, ambient, substrate, allow_repeats, distribution):
    n_max = n_layers if isinstance(n_layers, int) else n_layers[1]
    k_mat, k_d, k_n = jax.random.split(key, 3)
    m = candidates.shape[0]
    if allow_repeats:
        pick = jax.random.randint(k_mat, (n_stacks, n_max), 0, m)
    else:  # a random start and steps of 1 to m - 1 never repeat the neighbour
        steps = jax.random.randint(k_mat, (n_stacks, n_max), 1, m)
        steps = steps.at[:, 0].add(jax.random.randint(jax.random.fold_in(k_mat, 1), (n_stacks,), 0, m))
        pick = jnp.cumsum(steps, axis=1) % m
    u = jax.random.uniform(k_d, (n_stacks, n_max), limits.dtype)
    lo, hi = limits
    d = lo + (hi - lo) * u if distribution == "uniform" else lo * (hi / lo) ** u
    layers = candidates[pick]
    if not isinstance(n_layers, int):
        count = jax.random.randint(k_n, (n_stacks, 1), n_layers[0], n_max + 1)
        used = jnp.arange(n_max) < count
        d, layers = jnp.where(used, d, 0), jnp.where(used, layers, substrate)
    outer = lambda i: jnp.full((n_stacks, 1), i, jnp.int32)  # noqa: E731
    return jnp.concatenate([outer(ambient), layers.astype(jnp.int32), outer(substrate)], 1), d


def random_stacks(
    key,
    *,
    n_stacks: int,
    n_layers,
    materials: Sequence,
    thickness_range,
    ambient: int = 0,
    substrate: int = -1,
    layers=None,
    allow_repeats: bool = True,
    distribution: str = "uniform",
) -> Stack:
    """A batch of random coherent stacks, for data sets and global searches.

    ``materials`` holds numbers or materials; ``layers`` the indices that may sit inside the stack (default: all except ambient and
    substrate). ``n_layers`` is a number or ``(low, high)``; short stacks are padded. ``thickness_range`` is in metres, ``distribution`` is
    ``"uniform"`` or ``"log"``.
    """
    materials = tuple(m if is_material(m) else constant(m) for m in materials)
    ambient, substrate = ambient % len(materials), substrate % len(materials)
    if layers is None:
        layers = [i for i in range(len(materials)) if i not in (ambient, substrate)]
    if not len(layers) or (not allow_repeats and len(layers) < 2):
        raise ValueError("not enough layer materials to choose from")
    if distribution not in ("uniform", "log"):
        raise ValueError(f"distribution must be 'uniform' or 'log', got {distribution!r}")
    n_layers = n_layers if isinstance(n_layers, int) else tuple(n_layers)
    limits = jnp.asarray(thickness_range, float)
    layout, d = _random(key, n_stacks, n_layers, jnp.asarray(layers, jnp.int32), limits, ambient, substrate, allow_repeats, distribution)
    return Stack(materials, layout, d, ())
