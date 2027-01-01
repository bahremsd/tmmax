"""Truncated Taylor series in frequency: all orders in one sweep over the layers."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from ..core.coherent import _backward_scan
from .phase import derivative_tower

__all__ = ["Series", "log_series", "series_from_tower", "stack_series"]


@jax.tree_util.register_pytree_node_class
class Series:
    """Taylor coefficients on the last axis of ``c (..., K + 1)``; indexing works on the other axes."""

    def __init__(self, c):
        self.c = c

    def tree_flatten(self):
        return (self.c,), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)

    def __getitem__(self, index):
        return Series(self.c[index])

    def __add__(self, other):
        return Series(self.c + other.c) if isinstance(other, Series) else Series(self.c.at[..., 0].add(other))

    __radd__ = __add__

    def __neg__(self):
        return Series(-self.c)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, Series):
            return Series(self.c * other)
        a, b = self.c, other.c
        return Series(jnp.stack([sum(a[..., i] * b[..., m - i] for i in range(m + 1)) for m in range(a.shape[-1])], -1))

    __rmul__ = __mul__

    def __rtruediv__(self, other):
        """``other / self`` for a number ``other``."""
        b, q = self.c, []
        first = 1 / b[..., 0]
        for m in range(b.shape[-1]):
            total = sum(b[..., i] * q[m - i] for i in range(1, m + 1))
            q.append((other - total if m == 0 else -total) * first)
        return Series(jnp.stack(q, -1))


def series_from_tower(fn, omega, order: int):
    """Taylor coefficients of every output array of ``fn`` at ``omega``."""
    tower = derivative_tower(fn, omega, order)
    return jax.tree_util.tree_map(lambda *d: Series(jnp.stack([v / math.factorial(m) for m, v in enumerate(d)], -1)), *tower)


def log_series(s: Series) -> Series:
    """``log(s)``."""
    c, out = s.c, [jnp.log(s.c[..., 0])]
    for m in range(1, c.shape[-1]):
        total = sum(i * out[i] * c[..., m - i] for i in range(1, m))
        out.append((c[..., m] - total / m) / c[..., 0])
    return Series(jnp.stack(out, -1))


def stack_series(layers_fn, omega, order: int) -> tuple[Array, ...]:
    """Derivatives ``(a, a', ...)`` of ``(r, t, r_back, t_back)`` from ``layers_fn(omega) -> (interface coefficients, layer factors)``.

    It runs the recursion of the core on series, so the physics exists once.
    """
    coefficients, e = series_from_tower(layers_fn, omega, order)
    total, _ = _backward_scan(coefficients, e, remat=False, keep_gamma=False)
    scale = jnp.asarray([math.factorial(m) for m in range(order + 1)])
    return tuple(s.c * scale for s in total)
