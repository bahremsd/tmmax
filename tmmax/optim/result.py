"""The one result type of every optimiser in tmmax."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

__all__ = [
    "CONVERGED",
    "MAX_STEPS",
    "NON_FINITE",
    "NOT_RUN",
    "OptResult",
    "STALLED",
    "make_result",
    "status_name",
]

NOT_RUN, CONVERGED, MAX_STEPS, STALLED, NON_FINITE = range(5)
_NAMES = ("not run", "converged", "step limit reached", "stalled", "non-finite value")


class OptResult(NamedTuple):
    """``value`` is the quantity that was minimised (the plain sum of squares for least squares)."""

    params: Any  # physical parameters, same structure as params0
    value: Array
    n_steps: Array  # int32
    converged: Array  # bool, status == CONVERGED
    status: Array  # int32, see status_name
    history: Array  # (max_steps,) with NaN where unused, or (0,)


def make_result(params, value, n_steps, status, history=None) -> OptResult:
    """Build an :class:`OptResult` with consistent dtypes."""
    value = jnp.asarray(value)
    status = jnp.asarray(status, jnp.int32)
    history = jnp.zeros(0, value.dtype) if history is None else history
    return OptResult(params, value, jnp.asarray(n_steps, jnp.int32), status == CONVERGED, status, history)


def status_name(code) -> str:
    """Readable name of a status code (host side)."""
    return _NAMES[int(code)]
