"""Reflectance and transmittance of a film on a thick transparent substrate."""

from __future__ import annotations

from ..api import make_stack
from ..stack import Stack

__all__ = ["film_on_substrate"]


def film_on_substrate(film, substrate, d_film, d_substrate=1e-3, *, ambient="Air", exit_medium="Air", database=None) -> Stack:
    """``ambient | film | thick substrate | exit``. The substrate is incoherent, so its back side reflects without fringes.

    Fit it with ``polarization="u"``. Free names: ``"thickness[0]"``, ``"materials[1].…"``, ``"scale"``, ``"offset"``.
    """
    return make_stack([ambient, film, substrate, exit_medium], [d_film, d_substrate], incoherent=[False, True], database=database)
