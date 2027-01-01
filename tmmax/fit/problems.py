"""One fit for several measurements that share parameters."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import spectrum
from ..core.types import Spectrum
from ..optim import take, union_grid
from .least_squares import element_names, solve
from .model import FitModel, bind, fitted_stack, predict
from .model import _observed as observed
from .types import FitResult

__all__ = [
    "Dataset",
    "JointModel",
    "JointProblem",
    "dataset_chi2",
    "global_fit",
    "joint_model",
    "joint_residual",
    "joint_residual_parts",
]


class Dataset(NamedTuple):
    """One measurement in a joint fit."""

    model: FitModel
    data: Any  # FitData or tmmax.io.Measurement
    sample: str = ""  # data sets of one sample share one spectrum calculation when they can
    link: Mapping[str, str] = {}  # local name -> shared name; other names stay private as "name@dataset"
    weight: float = 1.0  # multiplies chi-square; keep 1 when sigma is honest
    name: str = ""


class JointModel(NamedTuple):
    """Host description made by :func:`joint_model`."""

    start: dict
    specs: dict
    names: tuple[str, ...]  # data set names


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["parts", "weights", "grids", "reg_data"],
    meta_fields=["links", "groups", "reg_fns"],
)
@dataclass(frozen=True, eq=False)
class JointProblem:
    """All data sets as one pytree."""

    parts: tuple  # FitProblem per data set
    weights: Array
    grids: tuple  # UnionGrid per shared group, else None
    reg_data: tuple
    links: tuple  # per data set ((local, global), ...)
    groups: tuple  # tuples of data set numbers that share one spectrum
    reg_fns: tuple


def _global_names(d, name):
    local = [b[0] for b in d.model.bindings]
    unknown = set(d.link) - set(local)
    if unknown:
        raise ValueError(f"{name}: link names {sorted(unknown)} are not free in this model; free are {local}")
    return tuple((n, d.link.get(n, f"{n}@{name}")) for n in local)


def _shareable(d, links):
    """Everything that decides whether two data sets see the same stack."""
    if d.model.paired or any(local == "aoi_offset" for local, _ in links):
        return None
    leaves = tuple(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(d.model.stack))
    bound = tuple((b[1:], g) for b, (_, g) in zip(d.model.bindings, links) if b[1] >= 0)
    return d.sample, jax.tree_util.tree_structure(d.model.stack), leaves, bound


def joint_model(datasets: Sequence[Dataset], *, specs=None, regularizers=()) -> tuple[JointModel, JointProblem]:
    """Join the parameters of all data sets (host side, checks start values and limits).

    ``specs`` overrides the ``Param`` of shared names.
    """
    names = tuple(d.name or f"data{i}" for i, d in enumerate(datasets))
    if len(set(names)) != len(names):
        raise ValueError(f"data set names must be unique, got {names}")
    start, limits, links = {}, {}, []
    for d, name in zip(datasets, names):
        if d.model.regularizers:
            raise ValueError(f"{name}: give regularizers to joint_model, not to the single models")
        table = _global_names(d, name)
        for local, shared in table:
            value, spec = d.model.start[local], d.model.specs[local]
            if shared in start and not np.array_equal(start[shared], value):
                raise ValueError(f"{shared!r} has different start values: {start[shared]} and {value} ({name})")
            if shared in limits and not specs and limits[shared] != spec:
                raise ValueError(f"{shared!r} has different Param settings in {name}; pass specs=...")
            start[shared], limits[shared] = value, spec
        links.append(table)
    limits.update(specs or {})
    keys = [_shareable(d, link) if d.sample else None for d, link in zip(datasets, links)]
    groups, seen = [], {}
    for i, key in enumerate(keys):
        if key is not None and key in seen:
            groups[seen[key]].append(i)
        else:
            if key is not None:
                seen[key] = len(groups)
            groups.append([i])
    parts = tuple(bind(d.model, d.data) for d in datasets)
    grids = tuple(union_grid([parts[i].obs.wavelength for i in g], [parts[i].obs.angle for i in g]) if len(g) > 1 else None for g in groups)
    problem = JointProblem(
        parts,
        jnp.asarray([d.weight for d in datasets], float),
        grids,
        tuple(r.data for r in regularizers),
        tuple(links),
        tuple(map(tuple, groups)),
        tuple(r.fn for r in regularizers),
    )
    return JointModel(start, limits, names), problem


def _view(pair, polarization):
    """What a data set with this polarization sees of a ``PolPair``."""
    if polarization == "both":
        return pair
    if polarization == "u":
        return Spectrum(*(0.5 * (getattr(pair.s, x) + getattr(pair.p, x)) for x in ("R", "T", "A")), None, None)
    return getattr(pair, polarization)


def joint_residual_parts(params: dict, joint: JointProblem) -> tuple[Array, ...]:
    """The weighted residual of every data set. Pure."""
    out = [None] * len(joint.parts)
    for group, grid in zip(joint.groups, joint.grids):
        local = [{a: params[b] for a, b in joint.links[i]} for i in group]
        if grid is None:
            values = [predict(local[0], joint.parts[group[0]])]
        else:
            stack = fitted_stack(local[0], joint.parts[group[0]])
            pair = spectrum(stack, grid.wavelengths, grid.angles, polarization="both")
            values = []
            for j, i in enumerate(group):
                part = joint.parts[i]
                seen = take(_view(pair, part.polarization), grid.angle_index[j], grid.wl_index[j])
                values.append(observed(local[j], part, seen))
        for i, value in zip(group, values):
            obs = joint.parts[i].obs
            out[i] = jnp.sqrt(joint.weights[i]) * jnp.ravel((value - obs.y) / obs.sigma)
    return tuple(out)


def joint_residual(params: dict, joint: JointProblem) -> Array:
    """All residuals and the rows of the regularizers. Pure."""
    extra = [jnp.ravel(fn(params, d)) for fn, d in zip(joint.reg_fns, joint.reg_data)]
    return jnp.concatenate([*joint_residual_parts(params, joint), *extra])


def global_fit(datasets: Sequence[Dataset], *, specs=None, regularizers=(), **kw) -> FitResult:
    """Fit all data sets together. Keyword arguments as in :func:`least_squares`; names are the shared ones."""
    model, problem = joint_model(datasets, specs=specs, regularizers=regularizers)
    opt, cov, space = solve(joint_residual, model.start, model.specs, problem, **kw)
    return FitResult(opt, cov, element_names(opt.params), model, problem, space)


def dataset_chi2(result: FitResult) -> dict[str, tuple[float, int]]:
    """``{data set: (chi-square, number of points)}``: shows which measurement disagrees."""
    parts = joint_residual_parts(result.opt.params, result.problem)
    return {name: (float(jnp.sum(r * r)), int(r.size)) for name, r in zip(result.model.names, parts)}
