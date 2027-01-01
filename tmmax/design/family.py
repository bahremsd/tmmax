"""Many designs for one problem: quality against number of layers and thickness."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import make_stack
from ..materials import nk
from .merits import merit
from .needle import NeedleStep, needle_step
from .optimize import refine
from .targets import TargetSet
from .topology import (
    Design,
    can_insert,
    design_from_stack,
    grow,
    insert_layer,
    merge_adjacent,
    n_layers,
    pad,
    remove_thin,
    total_optical_thickness,
)

__all__ = [
    "DesignFamily",
    "bare_substrate",
    "eliminate_one",
    "family_from_steps",
    "family_summary",
    "gradual_evolution",
    "pareto_front",
    "select_design",
]


class DesignFamily(NamedTuple):
    """Designs with a leading axis ``K``."""

    designs: Design
    merit: Array
    n_layers: Array
    optical_thickness: Array
    min_thickness: Array
    kind: Array  # 0 start, 1 after an insertion, 2 after a removal


def bare_substrate(incident, substrate, *, n_max: int = 8, database=None) -> Design:
    """A design without layers."""
    return pad(design_from_stack(make_stack([incident, substrate], [], database=database)), n_max)


def family_from_steps(designs: Sequence[Design], tset: TargetSet, wavelength0, *, kinds=None, merit_kw=None) -> DesignFamily:
    """Collect designs with the same materials (host side)."""
    size = max(d.active.shape[0] for d in designs)
    rows = [pad(d, size) for d in designs]
    stacked = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *rows)
    thin = [jnp.min(jnp.where(d.active, d.stack.thickness, jnp.inf)) for d in rows]
    return DesignFamily(
        stacked,
        jnp.stack([merit(d.stack, tset, **(merit_kw or {})) for d in rows]),
        jnp.stack([n_layers(d) for d in rows]),
        jnp.stack([total_optical_thickness(d, wavelength0) for d in rows]),
        jnp.stack(thin),
        jnp.asarray([1] * len(rows) if kinds is None else kinds, jnp.int32),
    )


def eliminate_one(design: Design, tset: TargetSet, *, merit_kw=None, refine_kw=None) -> tuple[Design, Array]:
    """Remove the layer that costs the least merit, join its neighbours and refine (host side)."""
    n = design.active.shape[0]
    kw = merit_kw or {}
    without = jax.vmap(lambda j: merge_adjacent(design._replace(active=design.active & (jnp.arange(n) != j))))(jnp.arange(n))
    values = jax.lax.map(lambda d: merit(d.stack, tset, **kw), without)
    j = jnp.argmin(jnp.where(design.active, values, jnp.inf))
    design = jax.tree_util.tree_map(lambda x: x[j], without)
    out = refine(design.stack, tset, free=design.active, merit_kw=merit_kw, **{"x64": "ignore", **(refine_kw or {})})
    thickness = jnp.where(design.active, out.params, 0)
    design = merge_adjacent(Design(design.stack.with_thickness(thickness), design.active & (thickness > 0)))
    return design, merit(design.stack, tset, **kw)


def _first_layer(design, tset, candidates, wavelength0, d_remove, merit_kw, refine_kw):
    """A bare substrate has no needle derivative (R changes with the square of a thin layer), so try one quarter wave of every candidate."""
    best = None
    for m in np.asarray(candidates).tolist():
        n = float(jnp.real(nk(design.stack.materials[m], jnp.asarray(wavelength0, float))))
        trial = insert_layer(design, -1, 0.0, m, wavelength0 / (4 * n))
        out = refine(trial.stack, tset, free=trial.active, merit_kw=merit_kw, **{"x64": "ignore", **(refine_kw or {})})
        if best is None or float(out.value) < best[1]:
            best = trial._replace(stack=trial.stack.with_thickness(out.params)), float(out.value)
    return remove_thin(best[0], d_remove)


def _thicken(design, tset, wavelength0, merit_kw):
    """Add half a wave to the layer where it costs least: more material gives the next needles something to work with."""
    s = design.stack
    n = jnp.stack([jnp.real(nk(m, jnp.asarray(wavelength0, float))) for m in s.materials])[s.layout[1:-1]]
    trials = s.thickness + jnp.diag(jnp.where(design.active, wavelength0 / (2 * n), 0))
    values = jax.lax.map(lambda d: merit(s.with_thickness(d), tset, **(merit_kw or {})), trials)
    j = jnp.argmin(jnp.where(design.active, values, jnp.inf))
    return design._replace(stack=s.with_thickness(trials[j]))


def gradual_evolution(
    start: Design,
    tset: TargetSet,
    *,
    candidates,
    wavelength0,
    optical_thickness_max=None,
    max_steps: int = 10,
    eliminate: bool = True,
    eliminate_tol=0.05,
    merit_kw=None,
    **needle_kw,
) -> DesignFamily:
    """Grow a design layer by layer and keep every stage (host side).

    When no thin layer helps any more, one layer grows by half a wave and the search goes on. With ``eliminate``, layers are removed again after each
    insertion while the merit rises by less than the fraction ``eliminate_tol``. Look at :func:`pareto_front` of the result and choose; the design with
    the lowest merit is seldom the best one to make.
    """
    designs, kinds, design = [start], [0], start
    if not int(n_layers(design)):
        design = _first_layer(design, tset, candidates, wavelength0, needle_kw.get("d_remove", 1e-9), merit_kw, needle_kw.get("refine_kw"))
        designs.append(design)
        kinds.append(1)
    for _ in range(max_steps):
        if not bool(can_insert(design)):
            design = grow(design)
        now = float(merit(design.stack, tset, **(merit_kw or {})))
        run = partial(needle_step, tset=tset, candidates=candidates, wavelength0=wavelength0, merit_kw=merit_kw, **needle_kw)
        step: NeedleStep = run(design)
        if not float(step.merit) < now * (1 - 1e-6):  # no thin layer helps here
            step = run(_thicken(design, tset, wavelength0, merit_kw))
        if not float(step.merit) < now * (1 - 1e-6):
            break
        if optical_thickness_max is not None and float(step.optical_thickness) > optical_thickness_max:
            break
        design, best = step.design, float(step.merit)
        designs.append(design)
        kinds.append(1)
        while eliminate and int(n_layers(design)) > 1:
            smaller, value = eliminate_one(design, tset, merit_kw=merit_kw, refine_kw=needle_kw.get("refine_kw"))
            if not float(value) <= best * (1 + eliminate_tol):
                break
            design = smaller
            designs.append(design)
            kinds.append(2)
    return family_from_steps(designs, tset, wavelength0, kinds=kinds, merit_kw=merit_kw)


def pareto_front(family: DesignFamily, *, keys: Sequence[str] = ("merit", "n_layers", "optical_thickness")) -> Array:
    """``(K,)`` bool: designs that no other design beats in every key. Smaller is better; write ``"-min_thickness"`` to prefer thick layers. Pure."""
    columns = [(-1 if k.startswith("-") else 1) * getattr(family, k.lstrip("-")).astype(jnp.result_type(float)) for k in keys]
    x = jnp.stack(columns, -1)
    no_worse = jnp.all(x[:, None] <= x[None], -1)
    better = jnp.any(x[:, None] < x[None], -1)
    beaten = jnp.any(no_worse & better, 0)
    return ~beaten & jnp.all(jnp.isfinite(x), -1)


def select_design(family: DesignFamily, *, merit_max=jnp.inf, n_layers_max=jnp.inf, optical_thickness_max=jnp.inf, min_thickness_min=0.0) -> Array:
    """Number of the best design inside the limits, or -1. Pure."""
    ok = (family.merit <= merit_max) & (family.n_layers <= n_layers_max) & (family.optical_thickness <= optical_thickness_max)
    ok = ok & (family.min_thickness >= min_thickness_min)
    return jnp.where(jnp.any(ok), jnp.argmin(jnp.where(ok, family.merit, jnp.inf)), -1)


def family_summary(family: DesignFamily) -> dict[str, np.ndarray]:
    """The numbers as NumPy columns (host side)."""
    return {k: np.asarray(getattr(family, k)) for k in ("merit", "n_layers", "optical_thickness", "min_thickness", "kind")}
