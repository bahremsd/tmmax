"""Material data types: small immutable pytrees.

Real parameters are leaves (never complex numbers, so gradients have one meaning); names, sources and
interpolation choices are static. Constructors do not check values, because they also run on tracers.
Classes are final: add a new material type by registering a rule with ``nk.register``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

__all__ = ["Constant", "Gridded", "MaterialMeta", "Tabulated"]


class MaterialMeta(NamedTuple):
    """Static description of a material. Keep it tiny: it is part of every compilation key."""

    name: str = ""
    source: str = ""
    doi: str = ""
    method: str = ""
    wl_min_m: float = 0.0
    wl_max_m: float = float("inf")
    temperature_K: float | None = None
    allow_gain: bool = False
    flags: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()


@partial(jax.tree_util.register_dataclass, data_fields=["n", "k"], meta_fields=["meta"])
@dataclass(frozen=True, eq=False)
class Constant:
    """A wavelength-independent index ``n + i k`` (``k > 0`` is loss)."""

    n: ArrayLike
    k: ArrayLike = 0.0
    meta: MaterialMeta = MaterialMeta("constant")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["wavelength_m", "n", "k", "n_coef", "k_coef"],
    meta_fields=["interp", "extrapolation", "meta", "space", "log_k", "k_floor"],
)
@dataclass(frozen=True, eq=False)
class Tabulated:
    """Measured ``n`` and ``k`` on ascending wavelengths in metres, each of shape ``(M,)``.

    ``interp`` is ``"linear"`` (the 1.x behaviour), ``"pchip"`` or ``"cubic"``; ``space`` the interpolation axis,
    ``"wavelength"`` or ``"energy"``; ``extrapolation`` is ``"clamp"`` (1.x), ``"linear"`` or ``"nan"``. Build smooth tables with
    ``tmmax.materials.make_tabulated``, which also stores the interpolation coefficients.
    """

    wavelength_m: Array
    n: Array
    k: Array
    interp: str = "linear"
    extrapolation: str = "clamp"
    meta: MaterialMeta = MaterialMeta()
    n_coef: Array | None = None  # slopes (pchip) or second derivatives (cubic) at the knots
    k_coef: Array | None = None
    space: str = "wavelength"
    log_k: bool = False
    k_floor: float = 1e-12

    def pad_to(self, length: int) -> Tabulated:
        """Repeat the last row up to ``length`` rows, so tables of different size share one shape."""
        extra = length - self.n.shape[-1]
        if self.interp != "linear" or self.space != "wavelength" or self.log_k:
            raise ValueError("only linear tables can be padded")
        if extra < 0:
            raise ValueError(f"cannot pad a table with {self.n.shape[-1]} rows to {length}")
        pad = partial(jnp.pad, pad_width=(0, extra), mode="edge")
        return Tabulated(pad(self.wavelength_m), pad(self.n), pad(self.k), self.interp, self.extrapolation, self.meta)


@partial(jax.tree_util.register_dataclass, data_fields=["wavelength", "n", "k", "in_range"], meta_fields=[])
@dataclass(frozen=True, eq=False)
class Gridded:
    """``n`` and ``k`` already evaluated on a fixed wavelength grid (made by ``tabulate``).

    ``in_range`` is ``False`` where the source table was clamped.
    """

    wavelength: Array
    n: Array
    k: Array
    in_range: Array
