"""Grid and paired layouts and memory-bounded evaluation.

The grid layout is ``(n_angles, n_wavelengths)`` as in tmmax 1.x. The paired layout is ``(n_points,)``
for lists of ``(wavelength_i, angle_i)``. Other batch axes are added by the caller with ``jax.vmap``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._memory_model import FORWARD_BYTES, GRAD_BYTES

__all__ = [
    "check_chunk_size",
    "estimate_memory",
    "evaluate",
    "grid_indices",
    "map_points",
    "suggest_chunk_size",
    "to_grid",
]


def grid_indices(n_angles: int, n_wl: int) -> tuple[Array, Array]:
    """Flat ``(wl_index, angle_index)`` of a grid with the angle as the slow axis."""
    return jnp.tile(jnp.arange(n_wl), n_angles), jnp.repeat(jnp.arange(n_angles), n_wl)


def check_chunk_size(chunk_size) -> None:
    """Raise ``ValueError`` unless ``chunk_size`` is ``None`` or an integer >= 1."""
    if chunk_size is None:
        return
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError(f"chunk_size must be None or an integer >= 1, got {chunk_size!r}")


def evaluate(point_fn: Callable, args, wl_idx: Array, ang_idx: Array, *, chunk_size: int | None = None):
    """Evaluate ``point_fn(args, i_wl, i_angle)`` for every index pair.

    ``point_fn`` returns a pytree for ONE point; the result has a leading axis ``n_points``. With
    ``chunk_size`` at most that many points are alive at once, also in the backward pass (each point
    is wrapped in ``jax.checkpoint``). Pass arrays through ``args``, not through a closure.
    """
    check_chunk_size(chunk_size)

    def f(index):
        return point_fn(args, *index)

    if chunk_size is None or chunk_size >= wl_idx.shape[0]:
        return jax.vmap(f)((wl_idx, ang_idx))
    return jax.lax.map(jax.checkpoint(f), (wl_idx, ang_idx), batch_size=int(chunk_size))


def to_grid(tree, n_angles: int, n_wl: int):
    """Reshape the leading axis of every leaf to ``(n_angles, n_wl)``."""
    return jax.tree_util.tree_map(lambda x: x.reshape((n_angles, n_wl) + x.shape[1:]), tree)


def map_points(solve: Callable, nk, wavelength, xi, q0, *params, chunk_size: int | None = None, paired: bool = False):
    """Map ``solve(nk (N+2,), wavelength, xi, q0, *params)`` over the grid or over pairs.

    ``nk`` is ``(n_wl, N+2)``, ``wavelength`` ``(n_wl,)``, ``xi`` and ``q0`` (or ``None``) ``(n_angles, n_wl)``, or
    ``(n_wl,)`` when ``paired``. ``params`` are shared by all points.
    """
    nk, wavelength, xi = map(jnp.asarray, (nk, wavelength, xi))
    check_chunk_size(chunk_size)
    shared = (None,) * len(params)
    if chunk_size is None:
        over_wl = jax.vmap(solve, in_axes=(0, 0, 0, 0, *shared))
        if paired:
            return over_wl(nk, wavelength, xi, q0, *params)
        return jax.vmap(over_wl, in_axes=(None, None, 0, 0, *shared))(nk, wavelength, xi, q0, *params)

    def point(args, i_wl, i_angle):
        nk_, wl_, xi_, q0_, *rest = args
        at = (i_wl,) if paired else (i_angle, i_wl)
        return solve(nk_[i_wl], wl_[i_wl], xi_[at], None if q0_ is None else q0_[at], *rest)

    args = (nk, wavelength, xi, q0, *params)
    n_wl = wavelength.shape[0]
    if paired:
        index = jnp.arange(n_wl)
        return evaluate(point, args, index, index, chunk_size=chunk_size)
    n_angles = xi.shape[0]
    return to_grid(evaluate(point, args, *grid_indices(n_angles, n_wl), chunk_size=chunk_size), n_angles, n_wl)


def _bytes_per_point(n_layers, dtype, grad):
    scale = jnp.finfo(np.dtype(dtype)).bits / 32  # no x64 canonicalisation: plain arithmetic
    return scale * (n_layers + 2) * (FORWARD_BYTES + (GRAD_BYTES if grad else 0))


def estimate_memory(n_angles: int, n_wl: int, n_layers: int, dtype=jnp.float32, grad: bool = False, chunk_size: int | None = None) -> int:
    """Rough peak temporary memory in bytes (about +-50 %) of one coherent solve."""
    points = n_angles * n_wl
    if chunk_size is not None:
        points = min(points, chunk_size)
    return int(points * _bytes_per_point(n_layers, dtype, grad))


def suggest_chunk_size(budget_bytes: float, n_layers: int, dtype=jnp.float32, grad: bool = False) -> int:
    """Largest ``chunk_size`` whose estimated memory stays below ``budget_bytes``."""
    return max(1, int(budget_bytes // _bytes_per_point(n_layers, dtype, grad)))
