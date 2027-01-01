"""From a design to predicted parts: thickness control, uniformity and index errors of one deposition run."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..api import Stack
from .errors import draw_thickness
from .index_errors import _draw_offsets, prepare_index_stack, with_index_offsets
from .spatial import spatial_map
from .uniformity import layer_thickness_maps, material_maps

__all__ = [
    "ControlResult",
    "DepositionResult",
    "IndependentErrors",
    "Process",
    "ProcessModel",
    "Uniformity",
    "fabricated_response",
    "simulate_deposition",
]


class ControlResult(NamedTuple):
    """What a thickness control delivers: thicknesses at the reference point and, optionally, what it saw."""

    thickness: Array  # (N,) metres
    index_scale: Array | None = None  # (n_slots,) relative index errors that the control used
    log: Any = ()


class IndependentErrors(NamedTuple):
    """Control with random errors from an error model of this package (quartz crystal, time)."""

    model: Any

    def run(self, key, stack: Stack) -> ControlResult:
        return ControlResult(draw_thickness(self.model, key, stack.thickness, stack.layout[1:-1]))


@partial(jax.tree_util.register_dataclass, data_fields=["holder", "sources", "mask", "reference_xy"], meta_fields=[])
@dataclass(frozen=True, eq=False)
class Uniformity:
    """Geometry of the chamber. ``sources`` has one source per material slot of the stack; ``None`` marks an outer medium."""

    holder: Any
    sources: tuple
    mask: Any = None
    reference_xy: Any = (0.0, 0.0)


class Process(NamedTuple):
    """``control`` has ``run(key, stack) -> ControlResult``; ``index_errors`` is a ``MaterialIndexOffset`` or ``None``."""

    control: Any
    uniformity: Uniformity | None = None
    index_errors: Any = None


class DepositionResult(NamedTuple):
    """One coated part."""

    thickness_maps: Array  # (N, ny, nx) metres
    reference_thickness: Array  # (N,) metres
    index_dn: Array | None  # (n_slots,)
    index_dk: Array | None
    log: Any


def simulate_deposition(stack: Stack, process: Process, key, *, xy_grid) -> DepositionResult:
    """Thickness of every layer at every point ``xy_grid (ny, nx, 2)`` of a part. Pure; map over keys for many parts."""
    k_control, k_index = jax.random.split(key)
    control = process.control.run(k_control, stack)
    xy = jnp.asarray(xy_grid)
    ids = stack.layout[1:-1]
    if process.uniformity is None:
        maps = jnp.ones((len(stack.materials), *xy.shape[:2]), xy.dtype)
    else:
        u = process.uniformity
        used = [s for s in u.sources if s is not None]
        given = material_maps(u.holder, used, xy, mask=u.mask, reference_xy=u.reference_xy)
        position = iter(range(len(used)))
        maps = jnp.stack([jnp.ones(xy.shape[:2], given.dtype) if s is None else given[next(position)] for s in u.sources])
    dn = dk = None
    if process.index_errors is not None:
        dn, dk = _draw_offsets(process.index_errors, k_index, len(stack.materials), control.thickness.dtype)
        deposited = jnp.zeros(len(stack.materials), bool).at[ids].set(True)
        dn, dk = jnp.where(deposited, dn, 0), jnp.where(deposited, dk, 0)
    if control.index_scale is not None:
        dn = control.index_scale if dn is None else dn + control.index_scale
        dk = jnp.zeros_like(dn) if dk is None else dk
    return DepositionResult(layer_thickness_maps(control.thickness, ids, maps), control.thickness, dn, dk, control.log)


def fabricated_response(stack: Stack, result: DepositionResult, wavelengths, angles=None, *, polarization="s", chunk_size=256, reducer=None) -> Any:
    """Spectrum of every pixel of a simulated part (see ``spatial_map``)."""
    if result.index_dn is not None:
        stack = with_index_offsets(prepare_index_stack(stack), result.index_dn, result.index_dk)
    return spatial_map(stack, result.thickness_maps, wavelengths, angles, polarization=polarization, chunk_size=chunk_size, reducer=reducer)


@partial(jax.tree_util.register_dataclass, data_fields=["process", "stack", "xy_grid"], meta_fields=[])
@dataclass(frozen=True, eq=False)
class ProcessModel:
    """Error model for ``monte_carlo``: the observable receives a :class:`DepositionResult` instead of a thickness vector."""

    process: Process
    stack: Stack
    xy_grid: Any

    def nominal(self) -> DepositionResult:
        """The perfect part, for ``monte_carlo(observable, model.nominal(), model, key)``."""
        d = self.stack.thickness
        maps = jnp.broadcast_to(d[:, None, None], (*d.shape, *jnp.shape(self.xy_grid)[:2]))
        like = jax.eval_shape(lambda k: self.draw(k, None), jax.random.key(0))
        zero = lambda s: None if s is None else jnp.zeros(s.shape, s.dtype)
        return DepositionResult(maps, d, zero(like.index_dn), zero(like.index_dk), jax.tree_util.tree_map(zero, like.log))

    def draw(self, key, nominal) -> DepositionResult:
        del nominal
        return simulate_deposition(self.stack, self.process, key, xy_grid=self.xy_grid)
