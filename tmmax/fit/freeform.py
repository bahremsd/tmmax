"""Free-form ``n`` and ``k`` on a few knots, and the penalties that keep such a fit well behaved."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..materials.evaluate import nk
from ..materials.interp import make_tabulated
from ..materials.models import register_model
from ..materials.types import MaterialMeta
from .model import Regularizer

__all__ = ["Knots", "prior", "smoothness"]


@register_model
class Knots:
    """``n`` and ``k`` at ``wavelength_m`` knots, joined by a monotone cubic. All three are free leaves; free ``n`` and ``k`` only."""

    wavelength_m: object
    n: object
    k: object
    meta: MaterialMeta = MaterialMeta("knots")


@nk.register
def _(m: Knots, wavelength_m):
    return nk(make_tabulated(m.wavelength_m, m.n, m.k, meta=m.meta), wavelength_m)


class _SecondDifference(NamedTuple):
    names: tuple

    def __call__(self, params, weight):
        return jnp.concatenate([weight * jnp.diff(params[name], 2) for name in self.names])


def _prior_rows(params, data):
    return jnp.concatenate([jnp.ravel((params[name] - mean) / sigma) for name, (mean, sigma) in data.items()])


def smoothness(*names: str, weight=1.0) -> Regularizer:
    """Rows ``weight * second difference`` of the named arrays. ``1 / weight`` is the roughness you accept."""
    return Regularizer(_SecondDifference(names), jnp.asarray(weight, float))


def prior(**values) -> Regularizer:
    """Rows ``(value - mean) / sigma`` from ``prior(**{"thickness[0]": (100e-9, 2e-9)})``."""
    return Regularizer(_prior_rows, {k: tuple(jnp.asarray(x, float) for x in v) for k, v in values.items()})
