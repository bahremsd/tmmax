"""Parameter pytrees and the map between physical values and well-scaled internal variables.

An optimiser works on one flat vector ``u (n_free,)``. ``from_internal(space, u)`` turns it into the pytree of physical
parameters; fixed leaves are constants and linked elements share one entry of ``u``.

Kinds of map (``s`` is the scale, the physical size of one internal step):

- ``none``: ``x = s u``
- ``sigmoid``: ``x = lo + (hi - lo) sigmoid(u)``; can approach but not reach a bound
- ``softplus``: ``x = lo + s softplus(u)`` or ``x = hi - s softplus(u)``
- ``box``: ``x = s u`` with ``u`` clipped by :func:`project`; can sit exactly on a bound
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = [
    "Param",
    "ParamSpace",
    "from_internal",
    "internal_bounds",
    "link_groups",
    "make_space",
    "physical_jacobian",
    "project",
    "ravel",
    "to_internal",
    "wrap_objective",
]

_NONE, _SIGMOID, _SOFTPLUS_LOW, _SOFTPLUS_HIGH, _BOX = range(5)
_TRANSFORMS = ("auto", "none", "sigmoid", "softplus", "box")


class Param(NamedTuple):
    """Description of one leaf. Bounds and scale are scalars or arrays that broadcast to the leaf."""

    lower: Any = None
    upper: Any = None
    scale: Any = "auto"  # "auto": the power of ten below |x0|
    transform: str = "auto"  # "auto": sigmoid with two bounds, softplus with one, none without
    fixed: Any = False  # bool, or one per element
    link: Any = None  # labels, one per element; equal labels share one variable, also across leaves


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["lower", "upper", "scale", "values"],
    meta_fields=["treedef", "shapes", "group", "kind"],
)
@dataclass(frozen=True, eq=False)
class ParamSpace:
    """Tables built by :func:`make_space`. Bounds, scales and fixed values are data; the structure is static."""

    lower: Array  # (n_free,) finite; 0 where unused
    upper: Array  # (n_free,) finite; 1 where unused
    scale: Array  # (n_free,)
    values: Array  # (n_elements,) starting values; used for the fixed elements
    treedef: Any
    shapes: tuple[tuple[int, ...], ...]
    group: tuple[int, ...]  # per element: index of its free variable, -1 when fixed
    kind: tuple[int, ...]  # per free variable

    @property
    def n_free(self) -> int:
        """Number of internal variables (static)."""
        return len(self.kind)


def link_groups(labels) -> tuple[int, ...]:
    """Map labels such as ``["H", "L", "H"]`` to group numbers in order of first appearance."""
    index: dict = {}
    return tuple(index.setdefault(label, len(index)) for label in labels)


def _spec_leaves(params0, specs):
    leaves, treedef = jax.tree_util.tree_flatten(params0)
    if specs is None:
        return leaves, treedef, [Param()] * len(leaves)
    if isinstance(specs, Param):
        return leaves, treedef, [specs] * len(leaves)
    flat = jax.tree_util.tree_leaves(specs, is_leaf=lambda x: x is None or isinstance(x, Param))
    if len(flat) != len(leaves):
        raise ValueError(f"specs has {len(flat)} entries for {len(leaves)} parameter leaves")
    return leaves, treedef, [Param() if s is None else s for s in flat]


def _kind(spec, lo, hi, x):
    transform = spec.transform
    if transform not in _TRANSFORMS:
        raise ValueError(f"transform must be one of {_TRANSFORMS}, got {transform!r}")
    if transform == "auto":
        transform = "none" if lo is None and hi is None else "softplus" if lo is None or hi is None else "sigmoid"
    if transform == "sigmoid" and (lo is None or hi is None):
        raise ValueError("the sigmoid transform needs both bounds")
    if transform == "softplus" and (lo is None) == (hi is None):
        raise ValueError("the softplus transform needs exactly one bound")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ValueError(f"start value {x:g} is outside its bounds [{lo}, {hi}]")
    if lo is not None and hi is not None and not lo < hi:
        raise ValueError(f"lower bound {lo:g} must be below the upper bound {hi:g}")
    if transform == "softplus":
        return _SOFTPLUS_LOW if hi is None else _SOFTPLUS_HIGH
    return {"none": _NONE, "sigmoid": _SIGMOID, "box": _BOX}[transform]


def make_space(params0, specs=None) -> ParamSpace:
    """Build the space for a pytree of parameters (host side, validates).

    ``specs`` mirrors ``params0`` with a :class:`Param` or ``None`` per leaf, or is one ``Param`` for all leaves.
    """
    leaves, treedef, flat_specs = _spec_leaves(params0, specs)
    group, values, tables, seen = [], [], [], {}
    for position, (leaf, spec) in enumerate(zip(leaves, flat_specs)):
        x = np.asarray(leaf, float) if not np.iscomplexobj(leaf) else None
        if x is None or np.issubdtype(np.asarray(leaf).dtype, np.integer) or np.asarray(leaf).dtype == bool:
            raise TypeError(f"parameter leaf {position} must be real floating point, got {np.asarray(leaf).dtype}")
        lo, hi = (None if b is None else np.broadcast_to(np.asarray(b, float), x.shape).ravel() for b in (spec.lower, spec.upper))
        labels = None if spec.link is None else list(np.asarray(spec.link, object).ravel())
        if labels is not None and len(labels) != x.size:
            raise ValueError(f"link needs {x.size} labels for parameter leaf {position}, got {len(labels)}")
        scale = None if isinstance(spec.scale, str) else np.broadcast_to(np.asarray(spec.scale, float), x.shape).ravel()
        fixed = np.broadcast_to(np.asarray(spec.fixed, bool), x.shape).ravel()
        for i, value in enumerate(x.ravel()):
            values.append(value)
            if fixed[i]:
                group.append(-1)
                continue
            key = (position, i) if labels is None else ("link", labels[i])
            if key in seen:
                group.append(seen[key])
                continue
            seen[key] = len(tables)
            group.append(len(tables))
            low, high = (None if b is None or not np.isfinite(b[i]) else float(b[i]) for b in (lo, hi))
            step = scale[i] if scale is not None else 10.0 ** math.floor(math.log10(abs(value))) if value else 1.0
            kind = _kind(spec, low, high, value)
            open_low, open_high = (-1e30, 1e30) if kind == _BOX else (0.0, 1.0)  # finite, so that gradients stay finite
            tables.append((open_low if low is None else low, open_high if high is None else high, step, kind))
    dtype = jnp.result_type(float, *(jnp.asarray(leaf).dtype for leaf in leaves))
    lower, upper, scale = (jnp.asarray([t[k] for t in tables], dtype) for k in range(3))
    shapes = tuple(np.shape(leaf) for leaf in leaves)
    return ParamSpace(lower, upper, scale, jnp.asarray(values, dtype), treedef, shapes, tuple(group), tuple(t[3] for t in tables))


def _unflatten(space, x):
    leaves, start = [], 0
    for shape in space.shapes:
        size = math.prod(shape)
        leaves.append(x[start : start + size].reshape(shape))
        start += size
    return space.treedef.unflatten(leaves)


def from_internal(space: ParamSpace, u: Array):
    """Physical parameters for the internal vector ``u (n_free,)``, with the structure of ``params0``."""
    lo, hi, s = (a.astype(u.dtype) for a in (space.lower, space.upper, space.scale))
    kind = jnp.asarray(space.kind, jnp.int32)
    curved = jnp.stack(
        [
            s * u,
            lo + (hi - lo) * jax.nn.sigmoid(u),
            lo + s * jax.nn.softplus(u),
            hi - s * jax.nn.softplus(u),
            s * u,
        ]
    )
    free = jnp.take_along_axis(curved, kind[None], axis=0)[0] if space.n_free else u
    group = np.asarray(space.group, int)
    fixed = space.values.astype(u.dtype)
    if not space.n_free:
        return _unflatten(space, fixed)
    return _unflatten(space, jnp.where(group >= 0, free[np.maximum(group, 0)], fixed))


def ravel(space: ParamSpace, params) -> Array:
    """Physical parameters as one vector ``(n_elements,)``."""
    leaves = space.treedef.flatten_up_to(params)
    return jnp.concatenate([jnp.ravel(jnp.asarray(leaf)) for leaf in leaves])


def to_internal(space: ParamSpace, params) -> Array:
    """Internal vector of physical parameters. Values on a bound are moved a little inside."""
    x = ravel(space, params)
    x = x.astype(jnp.result_type(float, x))
    group = np.asarray(space.group, int)
    first = np.array([int(np.flatnonzero(group == g)[0]) for g in range(space.n_free)], int)
    x = x[first]
    lo, hi, s = (a.astype(x.dtype) for a in (space.lower, space.upper, space.scale))
    eps = jnp.sqrt(jnp.finfo(x.dtype).eps)
    p = jnp.clip((x - lo) / (hi - lo), eps, 1 - eps)

    def inv_softplus(y):
        y = jnp.maximum(y, eps)
        return y + jnp.log(-jnp.expm1(-y))

    table = jnp.stack([x / s, jnp.log(p) - jnp.log1p(-p), inv_softplus((x - lo) / s), inv_softplus((hi - x) / s), x / s])
    if not space.n_free:
        return x
    return jnp.take_along_axis(table, jnp.asarray(space.kind, jnp.int32)[None], axis=0)[0]


def internal_bounds(space: ParamSpace) -> tuple[Array, Array]:
    """``(lo, hi)`` in internal units: finite for ``box`` variables, infinite for all others."""
    box = np.asarray(space.kind, int) == _BOX
    return jnp.where(box, space.lower / space.scale, -jnp.inf), jnp.where(box, space.upper / space.scale, jnp.inf)


def project(space: ParamSpace, u: Array) -> Array:
    """Clip the ``box`` variables into their bounds. Call it after every optimiser update."""
    lo, hi = internal_bounds(space)
    return jnp.clip(u, lo.astype(u.dtype), hi.astype(u.dtype))


def physical_jacobian(space: ParamSpace, u: Array) -> Array:
    """``d x / d u`` with shape ``(n_elements, n_free)``."""
    return jax.jacfwd(lambda v: ravel(space, from_internal(space, v)))(u)


def wrap_objective(fn):
    """``fn(params, data)`` as a function of internal variables: ``f(u, space, data)``."""

    def wrapped(u, space, data):
        return fn(from_internal(space, u), data)

    return wrapped
