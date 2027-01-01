"""Mixtures of materials as one material."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .dispersion import eps_to_nk
from .ema import eps_bruggeman, eps_bruggeman2, eps_linear, eps_looyenga, eps_lorentz_lorentz, eps_maxwell_garnett
from .evaluate import in_range, nk
from .types import Constant

__all__ = ["Mixture", "mixture", "porous"]

_MODELS = ("bruggeman", "maxwell_garnett", "looyenga", "lorentz_lorentz", "linear_eps")


@partial(jax.tree_util.register_dataclass, data_fields=["components", "fractions"], meta_fields=["model", "host", "depolarization"])
@dataclass(frozen=True, eq=False)
class Mixture:
    """An effective medium. ``fractions`` are volume fractions; only their ratios matter, because ``nk`` divides by the sum."""

    components: tuple
    fractions: Array
    model: str = "bruggeman"
    host: int = 0  # for "maxwell_garnett"
    depolarization: float = 1 / 3  # for "bruggeman"


def mixture(components: Sequence, fractions, *, model="bruggeman", host: int = 0, depolarization: float = 1 / 3) -> Mixture:
    """Mix materials (or numbers) with the given volume fractions.

    ``model``: ``"bruggeman"`` (no host), ``"maxwell_garnett"`` (inclusions in ``components[host]``, two phases), ``"looyenga"``, ``"lorentz_lorentz"``,
    ``"linear_eps"``.
    """
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}, got {model!r}")
    fractions = jnp.asarray(fractions, jnp.result_type(float))
    if len(components) != fractions.shape[0]:
        raise ValueError(f"{len(components)} components but {fractions.shape[0]} fractions")
    if model == "maxwell_garnett" and len(components) != 2:
        raise ValueError("maxwell_garnett mixes exactly two components")
    dtype = jnp.result_type(float)
    number = lambda c: isinstance(c, (int, float, complex, np.number))  # noqa: E731
    parts = tuple(Constant(jnp.asarray(complex(c).real, dtype), jnp.asarray(complex(c).imag, dtype)) if number(c) else c for c in components)
    return Mixture(parts, fractions, model, host, depolarization)


def porous(material, porosity, *, model="bruggeman") -> Mixture:
    """A material with a volume fraction ``porosity`` of empty pores."""
    p = jnp.asarray(porosity, jnp.result_type(float))
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}, got {model!r}")
    one = jnp.ones((), p.dtype)
    return Mixture((material, Constant(one, jnp.zeros((), p.dtype))), jnp.stack([1 - p, p]), model)


@nk.register
def _(m: Mixture, wavelength_m):
    eps = jnp.stack([jnp.broadcast_to(nk(c, wavelength_m), jnp.shape(wavelength_m)) for c in m.components]) ** 2
    f = m.fractions
    if m.model == "bruggeman":
        if len(m.components) == 2:
            out = eps_bruggeman2(eps[0], eps[1], f[0] / jnp.sum(f), depolarization=m.depolarization)
        else:
            out = eps_bruggeman(eps, f, depolarization=m.depolarization)
    elif m.model == "maxwell_garnett":
        other = 1 - m.host
        out = eps_maxwell_garnett(eps[m.host], eps[other], f[other] / jnp.sum(f))
    else:
        out = {"looyenga": eps_looyenga, "lorentz_lorentz": eps_lorentz_lorentz, "linear_eps": eps_linear}[m.model](eps, f)
    return eps_to_nk(out)


@in_range.register
def _(m: Mixture, wavelength_m):
    return jnp.all(jnp.stack([in_range(c, wavelength_m) for c in m.components]), 0)
