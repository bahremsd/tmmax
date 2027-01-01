"""Containers of the fitting layer."""

from __future__ import annotations

from typing import Any, NamedTuple

from jax import Array

from ..optim import Covariance, OptResult

__all__ = ["FitData", "FitResult"]


class FitData(NamedTuple):
    """Measured numbers. Grid: ``y (n_angles, n_wl)``; paired: every array ``(n_points,)``.

    A quantity with channels (``"RT"``, ``"NCS"``) has one leading axis more in ``y`` and ``sigma``.
    """

    wavelength: Array  # metres
    angle: Array  # radians
    y: Array
    sigma: Array  # standard deviation of y, > 0


class FitResult(NamedTuple):
    """What a fit returns. Lives on the host; ``print(tmmax.fit.format_report(result))`` shows it."""

    opt: OptResult  # opt.params holds the fitted values by name
    cov: Covariance
    names: tuple[str, ...]  # one per parameter element, in the order of cov.cov_x
    model: Any = None
    problem: Any = None  # the bound problem, for predictions and a new covariance
    space: Any = None
