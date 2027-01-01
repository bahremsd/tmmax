"""Needle optimisation: where does a new thin layer help?

A stack with a slot of zero thickness for every candidate material at many depths has the same spectrum. The gradient of the merit with respect to all
slot thicknesses, from one reverse pass, is the needle function of A. V. Tikhonravov et al., Appl. Opt. 35, 5493 (1996).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import make_stack
from ..batch import pad_stack
from ..stack import Stack
from .merits import merit, merit_loss
from .optimize import refine
from .targets import TargetSet
from .topology import (
    Design,
    can_insert,
    compact,
    grow,
    insert_layer,
    n_layers,
    remove_thin,
    total_optical_thickness,
)

__all__ = ["NeedleMap", "NeedleResult", "NeedleStep", "add_candidates", "best_needle", "needle_map", "needle_optimize", "needle_step"]


class NeedleMap(NamedTuple):
    """One entry per slot, ``(P,)``."""

    layer: Array  # -1 is the top surface
    frac: Array  # depth inside the layer, 0 to 1
    material: Array
    derivative: Array  # d merit / d thickness per metre; negative means that a needle helps
    valid: Array  # False for free places and for a needle of the same material as its neighbour


class NeedleStep(NamedTuple):
    """Design after one insertion; stacked over the steps in :class:`NeedleResult`."""

    design: Design
    merit: Array
    n_layers: Array
    optical_thickness: Array
    derivative: Array  # of the needle that was inserted


class NeedleResult(NamedTuple):
    """History of :func:`needle_optimize`; entry 0 is the refined start."""

    steps: tuple[NeedleStep, ...]
    best: Design


def add_candidates(design: Design, names: Sequence, *, database=None) -> tuple[Design, np.ndarray]:
    """Make sure that the materials are in the stack and return their numbers (host side)."""
    s = design.stack
    materials, numbers = list(s.materials), []
    extra = make_stack([s.materials[0], *names, s.materials[-1]], [1e-9] * len(names), database=database)
    for i in np.asarray(extra.layout)[1:-1]:
        m = extra.materials[i]
        leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(m)]
        for k, old in enumerate(materials):
            other = [np.asarray(x) for x in jax.tree_util.tree_leaves(old)]
            if type(old) is type(m) and len(leaves) == len(other) and all(np.array_equal(a, b) for a, b in zip(leaves, other)):
                numbers.append(k)
                break
        else:
            materials.append(m)
            numbers.append(len(materials) - 1)
    return Design(Stack(tuple(materials), s.layout, s.thickness, ()), design.active), np.array(numbers)


def _expand(design, candidates, n_sub, delta):
    """The stack with every layer cut into ``n_sub`` parts, each followed by one slot per candidate; slots on top first."""
    s, C = design.stack, candidates.shape[0]
    ids, d = s.layout[1:-1], s.thickness
    n = d.shape[0]
    top, inner = delta[:C], delta[C:].reshape(n, n_sub, C)
    parts = jnp.broadcast_to((d / n_sub)[:, None, None], (n, n_sub, 1))
    thick = jnp.concatenate([top, jnp.concatenate([parts, inner], -1).ravel()])
    host = jnp.broadcast_to(ids[:, None, None], (n, n_sub, 1))
    slots = jnp.broadcast_to(candidates, (n, n_sub, C))
    layout = jnp.concatenate([s.layout[:1], candidates, jnp.concatenate([host, slots], -1).ravel(), s.layout[-1:]])
    return Stack(s.materials, layout.astype(jnp.int32), thick, ())


@partial(jax.jit, static_argnames=("n_sub", "options"))
def _map(design, tset, candidates, n_sub, options):
    s, C = design.stack, candidates.shape[0]
    n = s.n_layers
    f = lambda delta: _root(merit_loss(_expand(design, candidates, n_sub, delta), tset, **dict(options)), options)  # noqa: E731
    slope = jax.grad(f)(jnp.zeros(C * (1 + n * n_sub), s.thickness.dtype))
    ids = s.layout[1:]  # layer j and, behind the last one, the exit medium
    first = ids[0]
    top_ok = (candidates != first) & (candidates != s.layout[0])
    k = jnp.arange(1, n_sub + 1)
    inside = candidates[None, None, :] != ids[:-1, None, None]
    at_end = (k == n_sub)[None, :, None] & (candidates[None, None, :] == ids[1:, None, None])
    ok = inside & ~at_end & design.active[:, None, None]
    shape = (n, n_sub, C)
    return NeedleMap(
        jnp.concatenate([jnp.full(C, -1), jnp.broadcast_to(jnp.arange(n)[:, None, None], shape).ravel()]).astype(jnp.int32),
        jnp.concatenate([jnp.zeros(C, slope.dtype), jnp.broadcast_to((k / n_sub)[None, :, None], shape).ravel().astype(slope.dtype)]),
        jnp.concatenate([candidates, jnp.broadcast_to(candidates, shape).ravel()]).astype(jnp.int32),
        slope,
        jnp.concatenate([top_ok, ok.ravel()]),
    )


def _root(value, options):
    if dict(options).get("form", "rms") != "rms":
        return value
    return jnp.where(value > 0, jnp.sqrt(jnp.where(value > 0, value, 1)), 0)


def _options(merit_kw):
    return tuple(sorted((merit_kw or {}).items()))


def needle_map(design: Design, tset: TargetSet, *, candidates, slots_per_layer: int = 8, merit_kw=None) -> NeedleMap:
    """The needle function at ``slots_per_layer`` depths of every layer, at the bottom of each part, and on top. Pure.

    ``candidates (C,)`` are material numbers of ``design.stack.materials``; see :func:`add_candidates`. The cost is one gradient of a stack with
    ``C + n_max slots_per_layer (1 + C)`` layers.
    """
    return _map(design, tset, jnp.asarray(candidates, jnp.int32), slots_per_layer, _options(merit_kw))


@partial(jax.jit, static_argnames=("n_scan", "options"))
def _best(nmap, design, tset, n_scan, options):
    score = jnp.where(nmap.valid, nmap.derivative, jnp.inf)
    i = jnp.argmin(score)
    layer, material = nmap.layer[i], nmap.material[i]
    # room for the split layer: the needle has zero thickness, so a dropped free place changes nothing
    wide = Design(pad_stack(design.stack, design.stack.n_layers + 2), jnp.concatenate([design.active, jnp.zeros(2, bool)]))

    def slope(frac):
        f = lambda t: _root(merit_loss(insert_layer(wide, layer, frac, material, t).stack, tset, **dict(options)), options)  # noqa: E731
        return jax.grad(f)(jnp.zeros((), design.stack.thickness.dtype))

    frac = (jnp.arange(n_scan) + 0.5) / n_scan
    scan = jax.lax.map(slope, frac.astype(design.stack.thickness.dtype), batch_size=8)
    j = jnp.argmin(scan)
    better = (layer >= 0) & (scan[j] < score[i])
    return layer, jnp.where(better, frac[j], nmap.frac[i]), material, jnp.where(better, scan[j], score[i])


def best_needle(nmap: NeedleMap, design: Design, tset: TargetSet, *, n_scan: int = 32, merit_kw=None) -> tuple[Array, Array, Array, Array]:
    """``(layer, frac, material, derivative)`` of the best slot, after a finer scan of the depth in its layer. Pure."""
    return _best(nmap, design, tset, n_scan, _options(merit_kw))


def _state(design, tset, wavelength0, derivative, merit_kw):
    return NeedleStep(
        design,
        merit(design.stack, tset, **(merit_kw or {})),
        n_layers(design),
        total_optical_thickness(design, wavelength0),
        jnp.asarray(derivative, float),
    )


def _polish(design, tset, d_remove, refine_kw, merit_kw):
    """Refine, drop thin layers, refine again if something was dropped."""
    kw = {"x64": "ignore", "merit_kw": merit_kw, **(refine_kw or {})}
    for _ in range(3):
        out = refine(design.stack, tset, free=design.active, **kw)
        design = compact(Design(design.stack.with_thickness(jnp.where(design.active, out.params, 0)), design.active & (out.params > 0)))
        thinner = remove_thin(design, d_remove)
        if int(n_layers(thinner)) == int(n_layers(design)):
            return thinner
        design = thinner
    return design


def needle_step(
    design: Design,
    tset: TargetSet,
    *,
    candidates,
    wavelength0,
    slots_per_layer: int = 8,
    needle_start=1e-9,
    d_remove=1e-9,
    refine_kw=None,
    merit_kw=None,
) -> NeedleStep:
    """One insertion: find the best place, insert, refine, remove thin layers (host side)."""
    nmap = needle_map(design, tset, candidates=candidates, slots_per_layer=slots_per_layer, merit_kw=merit_kw)
    layer, frac, material, slope = best_needle(nmap, design, tset, merit_kw=merit_kw)
    design = insert_layer(design, layer, frac, material, needle_start)
    return _state(_polish(design, tset, d_remove, refine_kw, merit_kw), tset, wavelength0, slope, merit_kw)


def needle_optimize(
    design: Design,
    tset: TargetSet,
    *,
    candidates,
    wavelength0,
    max_insertions: int = 20,
    merit_goal=None,
    stop_per_nm=1e-6,
    max_stall: int = 2,
    d_remove=1e-9,
    needle_start=1e-9,
    slots_per_layer: int = 8,
    refine_kw=None,
    merit_kw=None,
) -> NeedleResult:
    """Insert layers until no needle lowers the merit (host side).

    Arguments
    ---------
    candidates:
        Material numbers; see :func:`add_candidates`.
    stop_per_nm:
        Stop when the best needle lowers the merit by less than this per nanometre.
    max_stall:
        Stop after this many insertions without a lower merit.
    d_remove:
        Remove layers up to this thickness (metres) after each refinement.

    Use float64. The result is a local answer: another start gives another design.
    """
    design = _polish(design, tset, d_remove, refine_kw, merit_kw) if int(n_layers(design)) else design
    steps = [_state(design, tset, wavelength0, jnp.nan, merit_kw)]
    stall = 0
    for _ in range(max_insertions):
        if merit_goal is not None and float(steps[-1].merit) <= merit_goal:
            break
        if not bool(can_insert(design)):
            design = grow(design)
        step = needle_step(
            design,
            tset,
            candidates=candidates,
            wavelength0=wavelength0,
            slots_per_layer=slots_per_layer,
            needle_start=needle_start,
            d_remove=d_remove,
            refine_kw=refine_kw,
            merit_kw=merit_kw,
        )
        if not float(step.derivative) * 1e-9 < -stop_per_nm:
            break
        best = min(float(s.merit) for s in steps)
        steps.append(step)
        design = step.design
        stall = 0 if float(step.merit) < best * (1 - 1e-6) else stall + 1
        if stall >= max_stall:
            break
    return NeedleResult(tuple(steps), min(steps, key=lambda s: float(s.merit)).design)
