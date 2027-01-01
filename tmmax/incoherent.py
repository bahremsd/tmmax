"""Static coherency plan of a stack: which layers form coherent groups (pure Python, no JAX).

The plan depends only on the coherent/incoherent flags, never on thickness or wavelength, so it is built
once on the host and passed to ``jax.jit`` as a hashable static argument.

Index systems: *padded* indices count media, 0 and ``N+1`` are the half-spaces; the layer with padded index
``p`` is layer ``p - 1`` of the thickness array.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["CoherencyStructure", "coherency_structure"]


class CoherencyStructure(NamedTuple):
    """Hashable plan. The ``_bwd`` fields describe the flipped stack (used by the legacy kernel only)."""

    groups_fwd: tuple[tuple[int, int], ...]  # padded (first, last) layer of every coherent group
    incoh_idx_fwd: tuple[int, ...]  # padded indices of the incoherent media, both half-spaces included
    # One entry per pair of neighbouring incoherent media, named after what lies below the upper one:
    # >= 0 a bare interface under that medium, -g the coherent group number g-1. The last entry is N+1.
    order_fwd: tuple[int, ...]
    groups_bwd: tuple[tuple[int, int], ...]
    incoh_idx_bwd: tuple[int, ...]
    order_bwd: tuple[int, ...]


def _one_direction(flags):
    padded = (1, *flags, 1)
    groups, incoherent, order = [], [], []
    i = 0
    while i < len(padded):
        if padded[i]:
            incoherent.append(i)
            order.append(i)
            i += 1
            continue
        last = i
        while not padded[last + 1]:
            last += 1
        groups.append((i, last))
        order[-1] = -len(groups)  # the group starts at the incoherent medium above it
        i = last + 1
    return tuple(groups), tuple(incoherent), tuple(order)


def coherency_structure(flags) -> CoherencyStructure:
    """Build the plan from one flag per layer (true or 1 = incoherent). Host only."""
    flags = tuple(int(bool(f)) for f in flags)
    return CoherencyStructure(*_one_direction(flags), *_one_direction(flags[::-1]))
