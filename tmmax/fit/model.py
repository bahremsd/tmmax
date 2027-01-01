"""A stack with free and fixed numbers as a least-squares problem.

Free numbers have names, for example ``"thickness[0]"`` or ``"materials[1].a"`` (see :func:`list_parameters`), plus the instrument
numbers ``"aoi_offset"`` (radians), ``"scale"`` and ``"offset"``. The fixed part of the stack stays traced data, so one compiled
residual serves every start value and every measurement of the same shape.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import spectrum
from ..ellipsometry import ncs
from ..materials.evaluate import tabulate_materials
from ..optim import Param
from ..stack import Stack
from .types import FitData

__all__ = [
    "QUANTITIES",
    "FitModel",
    "FitProblem",
    "Regularizer",
    "bind",
    "fitted_stack",
    "list_parameters",
    "make_model",
    "predict",
    "residual",
]

INSTRUMENT = {"aoi_offset": 0.0, "scale": 1.0, "offset": 0.0}


def _r(out):
    return out.R


def _t(out):
    return out.T


def _a(out):
    return out.A


def _rt(out):
    return jnp.stack([out.R, out.T])


def _ncs(out):
    return jnp.stack(ncs(out))


QUANTITIES = {"R": _r, "T": _t, "A": _a, "RT": _rt, "NCS": _ncs}


class Regularizer(NamedTuple):
    """Extra residual rows ``fn(params, data) -> (k,)``; ``fn`` must be hashable and defined once."""

    fn: Callable
    data: Any = None


class FitModel(NamedTuple):
    """Host-side description made by :func:`make_model`."""

    stack: Stack
    bindings: tuple  # (name, leaf number, element index or None)
    start: dict
    specs: dict
    quantity: Callable
    polarization: str
    paired: bool
    regularizers: tuple
    label: str


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["stack", "obs", "reg_data"],
    meta_fields=["bindings", "quantity", "polarization", "paired", "reg_fns"],
)
@dataclass(frozen=True, eq=False)
class FitProblem:
    """A model with its measurement: a pytree whose static part is hashable."""

    stack: Stack
    obs: FitData
    reg_data: tuple
    bindings: tuple
    quantity: Callable
    polarization: str
    paired: bool
    reg_fns: tuple


def _named_leaves(stack):
    leaves = jax.tree_util.tree_flatten_with_path(stack)[0]
    return [(jax.tree_util.keystr(path).lstrip("."), leaf) for path, leaf in leaves]


def _is_float(leaf):
    return np.issubdtype(np.asarray(leaf).dtype, np.floating)


def list_parameters(stack: Stack) -> dict[str, tuple]:
    """Every real number of the stack that can be fitted, as ``{name: shape}``."""
    return {name: np.shape(leaf) for name, leaf in _named_leaves(stack) if _is_float(leaf)}


def _binding(name, table):
    if name in INSTRUMENT:
        return (name, -1, None), INSTRUMENT[name]
    if name in table:
        number, leaf = table[name]
        return (name, number, None), leaf
    match = re.fullmatch(r"(.*)\[(\d+)\]", name)
    if match and match[1] in table:
        number, leaf = table[match[1]]
        index = int(match[2])
        if np.ndim(leaf) == 1 and index < np.shape(leaf)[0]:
            return (name, number, index), np.asarray(leaf)[index]
        raise ValueError(f"{name!r}: {match[1]!r} has shape {np.shape(leaf)}")
    raise ValueError(f"unknown parameter {name!r}; choose from {sorted([*table, *INSTRUMENT])}")


def make_model(
    stack: Stack,
    free: dict,
    *,
    quantity="T",
    polarization: str = "s",
    paired: bool = False,
    regularizers=(),
    data_wavelengths=None,
) -> FitModel:
    """Choose which numbers of ``stack`` are free (host side).

    Arguments
    ---------
    free:
        ``{name: Param(...)}``; names come from :func:`list_parameters`. A name with an index frees one element. Everything else
        is fixed at its value in ``stack``, and free numbers start there.
    quantity:
        ``"R"``, ``"T"``, ``"A"``, ``"RT"`` (both, leading axis 2), ``"NCS"`` (ellipsometry, leading axis 3) or a module-level
        function of the ``Spectrum`` or ``PolPair``.
    polarization:
        ``"s"``, ``"p"``, ``"u"`` or ``"both"``; ``"NCS"`` always uses ``"both"``.
    paired:
        The measurement is a list of ``(wavelength, angle)`` points instead of a grid.
    regularizers:
        Extra residual rows: :class:`Regularizer`, ``smoothness``, ``prior``.
    data_wavelengths:
        Evaluate the materials without free numbers once on this grid. Saves time; the data must use the same grid.
    """
    if data_wavelengths is not None:
        used = {name.split("]")[0] for name in free if name.startswith("materials[")}
        fixed = tabulate_materials(stack.materials, data_wavelengths)
        stack = stack.with_materials(m if f"materials[{i}" in used else g for i, (m, g) in enumerate(zip(stack.materials, fixed)))
    leaves = _named_leaves(stack)
    table = {name: (i, leaf) for i, (name, leaf) in enumerate(leaves) if _is_float(leaf)}
    found = [_binding(name, table) for name in sorted(free)]
    whole = {number for (_, number, index), _ in found if index is None and number >= 0}
    for (name, number, index), _ in found:
        if index is not None and number in whole:
            raise ValueError(f"{name!r} is already part of a free array")
    fn = QUANTITIES.get(quantity, quantity) if isinstance(quantity, str) else quantity
    if not callable(fn):
        raise ValueError(f"quantity must be one of {sorted(QUANTITIES)} or a function, got {quantity!r}")
    dtype = jnp.result_type(float)
    return FitModel(
        stack,
        tuple(b for b, _ in found),
        {b[0]: jnp.asarray(value, dtype) for b, value in found},
        {name: free[name] if free[name] is not None else Param() for name in sorted(free)},
        fn,
        "both" if fn is _ncs else polarization,
        paired,
        tuple(regularizers),
        quantity if isinstance(quantity, str) else getattr(quantity, "__name__", "custom"),
    )


def bind(model: FitModel, data) -> FitProblem:
    """Attach measured data: ``FitData`` or a ``tmmax.io.Measurement``."""
    if hasattr(data, "layout"):
        from .data import check_measurement, to_fit_data

        check_measurement(model, data)
        data = to_fit_data(data)
    points = np.shape(data.wavelength) if model.paired else (np.size(data.angle), np.size(data.wavelength))
    if np.shape(data.y)[-len(points) :] != points or np.shape(data.sigma) != np.shape(data.y):
        raise ValueError(
            f"y has shape {np.shape(data.y)} and sigma {np.shape(data.sigma)}; expected {points} for {'paired' if model.paired else 'grid'} data"
        )
    dtype = jnp.result_type(float)
    return FitProblem(
        model.stack,
        FitData(*(jnp.atleast_1d(jnp.asarray(x, dtype)) for x in data)),
        tuple(r.data for r in model.regularizers),
        model.bindings,
        model.quantity,
        model.polarization,
        model.paired,
        tuple(r.fn for r in model.regularizers),
    )


def fitted_stack(params: dict, problem) -> Stack:
    """The stack with the values of ``params`` put in place (pure; ``problem`` may also be a ``FitModel``)."""
    leaves, treedef = jax.tree_util.tree_flatten(problem.stack)
    for name, number, index in problem.bindings:
        if number >= 0:
            value = params[name]
            leaves[number] = value if index is None else jnp.asarray(leaves[number]).at[index].set(value)
    return treedef.unflatten(leaves)  # type: ignore[attr-defined]


def _observed(params, problem, out):
    return problem.quantity(out) * params.get("scale", 1.0) + params.get("offset", 0.0)


def predict(params: dict, problem: FitProblem) -> Array:
    """Model values with the shape of ``problem.obs.y``. Pure."""
    out = spectrum(
        fitted_stack(params, problem),
        problem.obs.wavelength,
        problem.obs.angle + params.get("aoi_offset", 0.0),
        polarization=problem.polarization,
        paired=problem.paired,
    )
    return _observed(params, problem, out)


def _rows(params, problem, model_values):
    data = jnp.ravel((model_values - problem.obs.y) / problem.obs.sigma)
    extra = [jnp.ravel(fn(params, d)) for fn, d in zip(problem.reg_fns, problem.reg_data)]
    return jnp.concatenate([data, *extra])


def residual(params: dict, problem: FitProblem) -> Array:
    """``(model - y) / sigma`` followed by the rows of the regularizers. Pure."""
    return _rows(params, problem, predict(params, problem))


def replace_data(problem: FitProblem, obs: FitData) -> FitProblem:
    """The same problem with other measured values."""
    return dataclasses.replace(problem, obs=obs)
