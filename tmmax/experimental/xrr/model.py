"""Model curve with instrument effects, SLD from composition, and a fit."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ...optim import lm_fit
from .instrument import footprint_factor, smear_gaussian
from .io import XrrData
from .kernel import angle_from_q, reflectivity

__all__ = ["XrrModel", "fit_xrr", "neutron_sld", "number_density", "simulate", "xray_sld"]

CLASSICAL_ELECTRON_RADIUS = 2.8179403205e-5  # angstrom
AVOGADRO = 6.02214076e23


def number_density(mass_density, molar_mass, counts=1.0) -> Array:
    """Atoms per angstrom^3 from g/cm^3, g/mol and the number of atoms per formula unit."""
    return jnp.asarray(counts) * mass_density * AVOGADRO * 1e-24 / molar_mass


def xray_sld(n_atoms, f1, f2) -> Array:
    """SLD in 1/angstrom^2 from atoms per angstrom^3 and the scattering factors ``f1, f2`` of every element."""
    n = jnp.asarray(n_atoms)
    return CLASSICAL_ELECTRON_RADIUS * (jnp.sum(n * jnp.asarray(f1)) + 1j * jnp.sum(n * jnp.asarray(f2)))


def neutron_sld(n_atoms, b_coherent, b_absorption=0.0) -> Array:
    """SLD in 1/angstrom^2 from scattering lengths in fm."""
    n = jnp.asarray(n_atoms) * 1e-5
    return jnp.sum(n * jnp.asarray(b_coherent)) + 1j * jnp.sum(n * jnp.asarray(b_absorption))


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["sld_re", "sld_im", "thickness", "roughness", "scale", "background", "sample_length", "beam_width"],
    meta_fields=["wavelength", "profile", "width", "relative", "n_points"],
)
@dataclass(frozen=True, eq=False)
class XrrModel:
    """Sample and instrument. ``sample_length`` and ``beam_width`` switch the footprint on (both in one unit; needs ``wavelength``)."""

    sld_re: Any  # (N+2,) 1/angstrom^2
    sld_im: Any
    thickness: Any  # (N,) angstrom
    roughness: Any  # (N+1,) angstrom
    scale: Any = 1.0
    background: Any = 0.0
    sample_length: Any = None
    beam_width: Any = None
    wavelength: float | None = None
    profile: str = "uniform"
    width: str = "fwhm"
    relative: bool = False
    n_points: int = 17


def _curve(m: XrrModel, q):
    R = reflectivity(q, jnp.asarray(m.sld_re) + 1j * jnp.asarray(m.sld_im), m.thickness, m.roughness)
    if m.sample_length is None:
        return R
    return R * footprint_factor(angle_from_q(q, m.wavelength), sample_length=m.sample_length, beam_width=m.beam_width, profile=m.profile)


def simulate(m: XrrModel, q, dq=None) -> Array:
    """Measured curve: footprint inside the smearing, then scale and background. Pure."""
    q = jnp.asarray(q)
    R = _curve(m, q) if dq is None else smear_gaussian(_curve, m, q, dq, n_points=m.n_points, width=m.width, relative=m.relative)
    return m.scale * R + m.background


def _residual(params, problem):
    model, data, floor = problem
    import dataclasses

    curve = simulate(dataclasses.replace(model, **params), data.q, data.dq)
    return (jnp.log10(curve + floor) - jnp.log10(data.y + floor)) * jnp.log(10) * (data.y + floor) / data.sigma


def fit_xrr(model: XrrModel, data: XrrData, free: dict, *, floor=1e-12, **options):
    """Least-squares fit of the logarithm of the curve (host side). Returns ``(OptResult, Covariance)`` of ``tmmax.optim``.

    ``free`` maps field names of :class:`XrrModel` to a ``tmmax.optim.Param`` with bounds and scale. Fringes make many local minima: start with a
    thickness from the fringe spacing ``2 pi / d``.
    """
    unknown = set(free) - set(XrrModel.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    start = {name: jnp.asarray(getattr(model, name), jnp.result_type(float)) for name in free}
    return lm_fit(_residual, start, (model, data, jnp.asarray(floor)), free, absolute_sigma=True, **options)
