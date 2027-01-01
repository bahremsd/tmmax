"""Redheffer star product for 2x2 scattering blocks.

A block is the plain tuple ``(r, t, r_back, t_back)`` of everything between two planes. No growing
exponential is ever formed, so opaque and evanescent layers cannot overflow.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["COMBINE", "check_combine", "propagate", "star", "tree_product"]

#: Orders of the star products: one layer after the other, or neighbours in pairs.
COMBINE = ("scan", "associative")


def check_combine(combine: str) -> str:
    if combine not in COMBINE:
        raise ValueError(f"combine must be one of {list(COMBINE)}, got {combine!r}")
    return combine


def propagate(block, e):
    """Move the top reference plane of ``block`` up through a layer with ``e = exp(i k0 q d)``."""
    r, t, r_back, t_back = block
    return e * e * r, e * t, r_back, e * t_back


def star(top, below):
    """Join two blocks: ``top`` sits directly on ``below``."""
    r, t, rp, tp = top
    g, u, g_back, u_back = below
    inv = 1 / (1 - rp * g)
    return r + t * tp * g * inv, t * u * inv, g_back + u * rp * u_back * inv, tp * u_back * inv


def tree_product(blocks):
    """Star product of ``N`` blocks, first axis from the top down, by pairs of neighbours: about ``log2 N`` steps instead of ``N``.

    The product is associative, so this is the same block up to rounding. An odd block waits for the next step.
    """
    while (n := blocks[0].shape[0]) > 1:
        even = n - n % 2
        pairs = star(tuple(x[:even:2] for x in blocks), tuple(x[1:even:2] for x in blocks))
        blocks = pairs if n == even else jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b[-1:]]), tuple(pairs), tuple(blocks))
    return tuple(x[0] for x in blocks)
