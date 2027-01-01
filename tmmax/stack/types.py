"""The immutable ``Stack`` pytree and host-side helpers."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["Stack", "merge_identical", "reverse_stack"]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["materials", "layout", "thickness"],
    meta_fields=["incoherent"],
)
@dataclass(frozen=True, eq=False)
class Stack:
    """A planar multilayer: incidence medium, ``N`` layers, exit medium.

    ``layout`` is data, so swapping which material sits in a slot never recompiles. Use
    ``jax.grad(..., allow_int=True)`` to differentiate with respect to a whole ``Stack``.
    """

    materials: tuple  # unique Material pytrees
    layout: Array  # (N+2,) int32 index into materials; 0 is the incidence medium, N+1 the exit medium
    thickness: Array  # (N,) metres, 0 allowed
    incoherent: tuple[bool, ...] = ()  # static; () means all coherent, otherwise length N, True = incoherent

    @property
    def n_layers(self) -> int:
        """Number of layers ``N`` (static)."""
        return self.layout.shape[-1] - 2

    def with_thickness(self, thickness) -> Stack:
        """The same stack with other thicknesses."""
        return dataclasses.replace(self, thickness=thickness)

    def with_materials(self, materials) -> Stack:
        """The same stack with other material pytrees in the same slots."""
        return dataclasses.replace(self, materials=tuple(materials))


def reverse_stack(stack: Stack) -> Stack:
    """The same stack lit from the other side. Pure."""
    return dataclasses.replace(stack, layout=stack.layout[..., ::-1], thickness=stack.thickness[..., ::-1], incoherent=stack.incoherent[::-1])


def merge_identical(stack: Stack) -> Stack:
    """Merge neighbouring coherent layers of the same material by adding their thicknesses.

    Host side only: it changes ``N`` and therefore the compiled program.
    """
    layout, d = np.asarray(stack.layout), np.asarray(stack.thickness)
    flags = stack.incoherent or (False,) * len(d)
    keep: list[int] = []
    total: list[float] = []
    inc: list[bool] = []
    for index, thickness, flag in zip(layout[1:-1], d, flags):
        if keep and keep[-1] == index and not flag and not inc[-1]:
            total[-1] = total[-1] + thickness
        else:
            keep.append(index)
            total.append(thickness)
            inc.append(flag)
    return dataclasses.replace(
        stack,
        layout=jnp.asarray([layout[0], *keep, layout[-1]], jnp.int32),
        thickness=jnp.asarray(total, stack.thickness.dtype),
        incoherent=tuple(inc) if any(inc) else (),
    )
