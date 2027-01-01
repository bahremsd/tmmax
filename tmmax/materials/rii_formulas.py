"""The nine dispersion formulas of refractiveindex.info (``doc/Dispersion formulas.pdf`` of the database)."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

__all__ = ["rii_formula_n"]


def rii_formula_n(formula: int, coefficients, wavelength_um) -> Array:
    """Index ``n`` of formula ``1`` to ``9``; ``coefficients`` in file order, wavelength in micrometres. Pure."""
    x = jnp.asarray(wavelength_um)
    c = jnp.asarray(coefficients)
    x2 = x * x
    first, pairs = c[0], list(zip(c[1::2], c[2::2]))
    if formula in (1, 2):
        return jnp.sqrt(1 + first + sum(b * x2 / (x2 - (p * p if formula == 1 else p)) for b, p in pairs))
    if formula in (3, 5):
        total = first + sum(b * x**p for b, p in pairs)
        return jnp.sqrt(total) if formula == 3 else total
    if formula == 6:
        return 1 + first + sum(b / (p - 1 / x2) for b, p in pairs)
    size = 17 if formula == 4 else 6
    c = jnp.concatenate([c, jnp.zeros(max(size - c.shape[0], 0), c.dtype)])
    if formula == 4:

        def pole(a, b, d, e):
            return jnp.where(a == 0, 0.0, a * x**b / jnp.where(a == 0, 1.0, x2 - d**e))

        n2 = c[0] + pole(*c[1:5]) + pole(*c[5:9]) + sum(b * x**p for b, p in zip(c[9::2], c[10::2]))
        return jnp.sqrt(n2)
    if formula == 7:
        u = 1 / (x2 - 0.028)
        return c[0] + c[1] * u + c[2] * u * u + c[3] * x2 + c[4] * x2**2 + c[5] * x2**3
    if formula == 8:
        y = c[0] + c[1] * x2 / (x2 - c[2]) + c[3] * x2
        return jnp.sqrt((1 + 2 * y) / (1 - y))
    if formula == 9:
        return jnp.sqrt(c[0] + c[1] / (x2 - c[2]) + c[3] * (x - c[4]) / ((x - c[4]) ** 2 + c[5]))
    raise ValueError(f"refractiveindex.info has the formulas 1 to 9, got {formula!r}")
