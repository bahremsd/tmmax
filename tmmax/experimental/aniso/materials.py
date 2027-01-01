"""Uniaxial and biaxial materials, built from ordinary (isotropic) material objects, and their evaluation for a stack."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...materials import in_range, is_material, nk
from ...materials.types import MaterialMeta
from .tensors import biaxial_eps, diagonal_eps, isotropic_eps, uniaxial_eps

__all__ = [
    "Biaxial",
    "Uniaxial",
    "from_rii_uniaxial",
    "is_diagonal",
    "nk_principal",
    "nk_tensor",
    "resolve_principal",
    "resolve_tensors",
    "validate_aniso",
]

AXES = ("x", "y", "z", "tilted")


@partial(jax.tree_util.register_dataclass, data_fields=["no", "ne", "theta", "phi"], meta_fields=["optic_axis", "meta"])
@dataclass(frozen=True, eq=False, kw_only=True)
class Uniaxial:
    """Ordinary and extraordinary index. ``theta`` and ``phi`` (radians) count only with ``optic_axis="tilted"``."""

    no: Any
    ne: Any
    optic_axis: str = "z"
    theta: Any = 0.0
    phi: Any = 0.0
    meta: MaterialMeta = MaterialMeta("uniaxial")


@partial(jax.tree_util.register_dataclass, data_fields=["nx", "ny", "nz", "euler"], meta_fields=["meta"])
@dataclass(frozen=True, eq=False, kw_only=True)
class Biaxial:
    """Three principal indices. ``euler`` holds the z-x-z angles in radians; ``None`` keeps the axes along ``x, y, z``."""

    nx: Any
    ny: Any
    nz: Any
    euler: Any = None
    meta: MaterialMeta = MaterialMeta("biaxial")


def _anisotropic(material, wavelength_m):
    raise TypeError(
        f"{type(material).__name__} is anisotropic. tmmax.spectrum() and resolve_nk() take isotropic materials only; "
        "use tmmax.experimental.aniso (rt_diagonal for axes along x, y, z, else aniso_rt)"
    )


nk.register(Uniaxial, _anisotropic)
nk.register(Biaxial, _anisotropic)


def is_diagonal(material) -> bool:
    """``True`` if the type and the static fields say that the tensor is diagonal in the laboratory frame."""
    if isinstance(material, Uniaxial):
        return material.optic_axis != "tilted"
    return not isinstance(material, Biaxial) or material.euler is None


def nk_principal(material, wavelength_m) -> Array:
    """Complex indices ``(..., 3)`` along the principal axes of the crystal; for ``optic_axis`` x, y or z in the order of the laboratory axes."""
    if isinstance(material, Biaxial):
        return jnp.stack([nk(m, wavelength_m) for m in (material.nx, material.ny, material.nz)], -1)
    if isinstance(material, Uniaxial):
        o, e = nk(material.no, wavelength_m), nk(material.ne, wavelength_m)
        return jnp.stack([e if material.optic_axis == axis or (axis == "z" and material.optic_axis == "tilted") else o for axis in "xyz"], -1)
    n = nk(material, wavelength_m)
    return jnp.stack([n, n, n], -1)


def nk_tensor(material, wavelength_m) -> Array:
    """Relative permittivity ``(..., 3, 3)`` in the laboratory frame."""
    n = nk_principal(material, wavelength_m)
    if is_diagonal(material):
        return diagonal_eps(n[..., 0], n[..., 1], n[..., 2])
    if isinstance(material, Uniaxial):
        return uniaxial_eps(n[..., 0], n[..., 2], theta=material.theta, phi=material.phi).astype(n.dtype)
    return biaxial_eps(n[..., 0], n[..., 1], n[..., 2], euler=material.euler).astype(n.dtype)


def _gather(values, layout):
    dtype = jnp.result_type(*values)
    return jnp.moveaxis(jnp.stack([v.astype(dtype) for v in values])[jnp.asarray(layout)], 0, 1)


def resolve_principal(materials, layout, wavelengths) -> Array:
    """``(n_wl, N+2, 3)`` for :func:`rt_diagonal`. ``layout`` picks the material of every medium, as in ``tmmax.Stack``."""
    for i, m in enumerate(materials):
        if not is_diagonal(m):
            raise ValueError(f"material {i} is tilted; use resolve_tensors and aniso_rt")
    return _gather([nk_principal(m, wavelengths) for m in materials], layout)


def resolve_tensors(materials, layout, wavelengths) -> Array:
    """``(n_wl, N+2, 3, 3)``; isotropic materials give ``n^2 I``."""
    one = lambda m: nk_tensor(m, wavelengths) if isinstance(m, (Uniaxial, Biaxial)) else isotropic_eps(nk(m, wavelengths))
    return _gather([one(m) for m in materials], layout)


def from_rii_uniaxial(shelf: str, book: str, page_o: str, page_e: str, *, optic_axis: str = "z", theta=0.0, phi=0.0, **load) -> Uniaxial:
    """Ordinary and extraordinary page of refractiveindex.info, for example ``("main", "Al2O3", "Malitson-o", "Malitson-e")`` (reads files)."""
    from ...io.rii import load_rii

    o, e = load_rii(shelf, book, page_o, **load), load_rii(shelf, book, page_e, **load)
    return Uniaxial(no=o, ne=e, optic_axis=optic_axis, theta=theta, phi=phi, meta=MaterialMeta(f"{book} {page_o} / {page_e}"))


def validate_aniso(material, wavelength_m=None) -> None:
    """Raise ``ValueError`` for a wrong axis, a wrong shape, or components that do not cover ``wavelength_m`` (host side)."""
    if not isinstance(material, (Uniaxial, Biaxial)):
        raise ValueError(f"expected Uniaxial or Biaxial, got {type(material).__name__}")
    uniaxial = isinstance(material, Uniaxial)
    parts = {"no": material.no, "ne": material.ne} if uniaxial else {"nx": material.nx, "ny": material.ny, "nz": material.nz}
    if uniaxial and material.optic_axis not in AXES:
        raise ValueError(f"optic_axis must be one of {AXES}, got {material.optic_axis!r}")
    if not uniaxial and material.euler is not None and np.shape(material.euler)[-1:] != (3,):
        raise ValueError(f"euler must hold 3 angles, got shape {np.shape(material.euler)}")
    angles = (material.theta, material.phi) if uniaxial else (0.0 if material.euler is None else material.euler,)
    if not all(np.isfinite(a).all() for a in angles):
        raise ValueError("angles must be finite")
    for name, m in parts.items():
        if not is_material(m) or isinstance(m, (Uniaxial, Biaxial)):
            raise ValueError(f"{name} must be an isotropic material, got {type(m).__name__}")
        if wavelength_m is not None and not np.asarray(in_range(m, jnp.asarray(wavelength_m))).all():
            raise ValueError(f"the data of {name} do not cover all wavelengths")
