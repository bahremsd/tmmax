"""A composable model of a photometric measurement: cone, slit, polarization and thick substrate in one solver call."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import solve_stack
from ..core import PolPair
from ..core.types import Spectrum
from .bandwidth import SpectralQuadrature, expand_wavelengths, reduce_bandwidth, slit_quadrature
from .cone import AngleQuadrature, cone_quadrature, diffuse_quadrature, half_angle_from_fnumber
from .polarization import polarization_weights

__all__ = [
    "Measurement",
    "PolarizationState",
    "camera_cone",
    "check_measurement",
    "collimated",
    "hemispherical",
    "measure",
    "measurement_cost",
    "microscope",
    "spectrophotometer",
    "sphere_d8",
    "stack_forward",
]


class PolarizationState(NamedTuple):
    """Linear polarization of a collimated beam (``tmmax.measurement.polarization``)."""

    degree: Any = 0.0
    azimuth: Any = 0.0
    sensitivity: Any = None  # detector gains (g_s, g_p)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["cone", "bandwidth", "polarization", "xi", "scale"],
    meta_fields=["substrate_orders"],
)
@dataclass(frozen=True, eq=False)
class Measurement:
    """What the instrument does to the ideal spectrum. ``None`` switches an effect off."""

    cone: AngleQuadrature | None = None  # carries its own polarization weights
    bandwidth: SpectralQuadrature | None = None
    polarization: PolarizationState | None = None  # only without a cone
    xi: Any = 0.0  # n0 sin(angle) of a collimated beam
    scale: Any = 1.0  # factor on the result, 0 for a blocked specular beam
    substrate_orders: int | None = None  # static, round trips in one thick layer


def stack_forward(stack, xi, wavelengths, *, orders=None) -> PolPair:
    """``PolPair`` of ``Spectrum`` for a ``Stack``: the default ``forward`` of :func:`measure`."""
    res, _, _ = solve_stack(stack, wavelengths, xi=xi, polarization="both", n_orders=orders)
    return PolPair(*(Spectrum(x.R, x.T, 1 - x.R - x.T) for x in res))


def measure(forward: Callable, params, wavelengths, measurement: Measurement, *, quantity: str = "T") -> Array:
    """Measured ``R``, ``T`` or ``A`` at the nominal wavelengths, ``(n_wl,)``. Pure.

    ``forward(params, xi, wavelengths)`` returns a ``PolPair`` of ``Spectrum`` (or of arrays) on the grid ``(n_xi, n_wl)``; use
    :func:`stack_forward` with a ``Stack`` as ``params``. It gets ``orders=`` when ``substrate_orders`` is set.
    """
    m = measurement
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    grid = wl if m.bandwidth is None else expand_wavelengths(wl, m.bandwidth)
    if m.cone is not None:
        xi, ws, wp = m.cone
    else:
        state = PolarizationState() if m.polarization is None else m.polarization
        ws, wp = polarization_weights(degree=state.degree, azimuth=state.azimuth)
        if state.sensitivity is not None:
            ws, wp = ws * state.sensitivity[0], wp * state.sensitivity[1]
            ws, wp = ws / (ws + wp), wp / (ws + wp)
        xi, ws, wp = (jnp.atleast_1d(jnp.asarray(x, wl.dtype)) for x in (m.xi, ws, wp))
    kw = {} if m.substrate_orders is None else {"orders": m.substrate_orders}
    pair = forward(params, xi, grid, **kw)
    s, p = (getattr(x, quantity) if hasattr(x, quantity) else x for x in pair)
    out = ws.astype(s.dtype) @ s + wp.astype(p.dtype) @ p
    if quantity == "A":
        out = out / jnp.sum(ws + wp)
    if m.bandwidth is not None:
        out = reduce_bandwidth(out, m.bandwidth, wl.shape[0])
    return out * m.scale


def measurement_cost(measurement: Measurement, n_wl: int) -> int:
    """Number of solver points ``(angles x wavelengths x polarizations)``, to choose a ``chunk_size``."""
    rays = 1 if measurement.cone is None else measurement.cone.xi.shape[0]
    lines = 1 if measurement.bandwidth is None else measurement.bandwidth.weights.shape[0]
    return 2 * rays * lines * n_wl


def check_measurement(measurement: Measurement) -> None:
    """Edge check: consistent parts, weights that add up."""
    m = measurement
    if m.cone is not None and m.polarization is not None:
        raise ValueError("a cone carries its own polarization weights; set polarization in cone_quadrature instead")
    if m.cone is not None and float(np.sum(m.cone.w_s) + np.sum(m.cone.w_p)) > 1 + 1e-5:
        raise ValueError("the cone weights add up to more than 1")
    if m.bandwidth is not None and abs(float(np.sum(m.bandwidth.weights)) - 1) > 1e-5:
        raise ValueError("the slit weights must add up to 1")
    if m.substrate_orders is not None and m.substrate_orders < 1:
        raise ValueError("substrate_orders must be None or >= 1")


def collimated(angle: float = 0.0, *, n0: float = 1.0, polarization: PolarizationState | None = None) -> Measurement:
    """A parallel beam at one angle."""
    return Measurement(xi=n0 * np.sin(angle), polarization=polarization)


def spectrophotometer(
    *, sbw: float, half_angle: float = 0.0, polarization: PolarizationState | None = None, n_theta: int = 6, n_slit: int = 9
) -> Measurement:
    """Normal-incidence instrument with a triangular slit of spectral bandwidth ``sbw`` (metres)."""
    cone = cone_quadrature(half_angle, n_theta=n_theta) if half_angle else None
    slit = slit_quadrature(sbw, n=n_slit) if sbw else None
    return Measurement(cone=cone, bandwidth=slit, polarization=None if cone is not None else polarization)


def sphere_d8(*, specular: str = "included", aperture: float = 0.0, sbw: float = 0.0) -> Measurement:
    """Integrating sphere d/8 deg. By reciprocity it equals a beam at 8 deg collected over the hemisphere.

    A smooth film has no diffuse reflection, so ``specular="excluded"`` (SCE) reads 0.
    """
    if specular not in ("included", "excluded"):
        raise ValueError(f"specular must be 'included' or 'excluded', got {specular!r}")
    tilt = np.deg2rad(8.0)
    cone = cone_quadrature(aperture, tilt=tilt) if aperture else None
    return Measurement(cone=cone, xi=np.sin(tilt), bandwidth=slit_quadrature(sbw) if sbw else None, scale=1.0 if specular == "included" else 0.0)


def microscope(na: float, *, medium_index: float = 1.0, n_theta: int = 16) -> Measurement:
    """Objective with numerical aperture ``na`` in a medium of index ``medium_index``."""
    return Measurement(cone=cone_quadrature(float(np.arcsin(na / medium_index)), medium_index=medium_index, n_theta=n_theta))


def camera_cone(chief_ray: float, f_number: float, *, convention: str = "paraxial") -> Measurement:
    """Cone of a lens of the given f-number whose chief ray hits the filter at ``chief_ray`` radians."""
    half = half_angle_from_fnumber(f_number, convention=convention)
    return Measurement(cone=cone_quadrature(half, tilt=chief_ray))


def hemispherical(*, medium_index: float = 1.0, n: int = 16) -> Measurement:
    """Lambertian illumination."""
    return Measurement(cone=diffuse_quadrature(n, medium_index=medium_index))
