"""Repair a coating during its deposition: keep what is done, optimize what is left."""

from __future__ import annotations

import numpy as np

from ..api import Stack
from ..optim import OptResult
from .optimize import refine
from .targets import TargetSet

__all__ = ["reoptimize_remaining"]


def reoptimize_remaining(produced: Stack, n_deposited: int, targets: TargetSet, **refine_kw) -> OptResult:
    """Refine the layers that are not deposited yet.

    ``produced`` holds the real thicknesses of the finished layers (for example from ``tmmax.fit.reverse_engineer``) and the design values of the
    others. Deposition starts at the substrate, so the last ``n_deposited`` layers are finished.
    """
    if not 0 <= n_deposited < produced.n_layers:
        raise ValueError(f"n_deposited must be between 0 and {produced.n_layers - 1}, got {n_deposited}")
    free = np.arange(produced.n_layers) < produced.n_layers - n_deposited
    return refine(produced, targets, free=free, **refine_kw)
