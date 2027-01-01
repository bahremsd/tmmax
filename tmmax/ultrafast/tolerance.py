"""How much does the dispersion of a coating move with thickness errors?"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..manufacturing import directional_shift, error_covariance, linear_error_std, monte_carlo, thickness_jacobian
from ..stack import Stack
from .dispersion import dispersion_at
from .units import wavelength_to_omega

__all__ = [
    "DispersionObservable",
    "DispersionTolerance",
    "band_variance",
    "dispersion_observable",
    "gdd_sigma_penalty",
    "gdd_tolerance",
    "systematic_shift",
]

_ORDER = {"gd": 1, "gdd": 2, "tod": 3}


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["stack", "omega", "angles"],
    meta_fields=["polarization", "side", "quantity", "field"],
)
@dataclass(frozen=True, eq=False)
class DispersionObservable:
    """``thickness (N,) -> GD, GDD or TOD (n_angles, n_omega)``; usable with every function of ``tmmax.manufacturing``."""

    stack: Stack
    omega: Array
    angles: Array | None = None
    polarization: str = "s"
    side: str = "front"
    quantity: str = "r"
    field: str = "gdd"

    def __call__(self, thickness):
        out = dispersion_at(
            self.stack.with_thickness(thickness),
            self.omega,
            angles=self.angles,
            polarization=self.polarization,
            side=self.side,
            quantity=self.quantity,
            orders=(_ORDER[self.field],),
        )
        return getattr(out, self.field)


class DispersionTolerance(NamedTuple):
    """Arrays ``(n_angles, n_omega)``; the Jacobian has a last axis ``N`` and is per metre."""

    omega: Array
    nominal: Array
    std_linear: Array
    jacobian: Array
    mc: object | None


def dispersion_observable(
    stack, wavelengths=None, *, omegas=None, angles=None, field="gdd", polarization="s", side="front", quantity="r"
) -> DispersionObservable:
    """Build the observable (host side)."""
    if (wavelengths is None) == (omegas is None):
        raise ValueError("give wavelengths or omegas, exactly one of them")
    if field not in _ORDER or polarization not in ("s", "p"):
        raise ValueError(f"field must be one of {list(_ORDER)} and polarization 's' or 'p'")
    omega = wavelength_to_omega(jnp.atleast_1d(jnp.asarray(wavelengths))) if omegas is None else jnp.atleast_1d(jnp.asarray(omegas))
    angles = None if angles is None else jnp.atleast_1d(jnp.asarray(angles))
    return DispersionObservable(stack, omega, angles, polarization, side, quantity, field)


def gdd_tolerance(
    obs: DispersionObservable, error_model, key=None, *, n_samples: int = 0, batch_size=256, deposition_order="from_exit"
) -> DispersionTolerance:
    """Nominal curve and its standard deviation by linear propagation; with ``key`` and ``n_samples`` also by Monte Carlo."""
    d, ids = obs.stack.thickness, obs.stack.layout[1:-1]
    jac = thickness_jacobian(obs, d)
    std = linear_error_std(jac, error_covariance(error_model, d, ids, deposition_order))
    mc = None
    if n_samples:
        mc = monte_carlo(obs, d, error_model, key, n_samples=n_samples, batch_size=batch_size, material_ids=ids, deposition_order=deposition_order)
    return DispersionTolerance(obs.omega, obs(d), std, jac, mc)


def systematic_shift(obs: DispersionObservable, relative_error, *, material_mask) -> Array:
    """First-order change when all layers in ``material_mask (N,)`` are too thick by ``relative_error``. Pure."""
    d = obs.stack.thickness
    return directional_shift(obs, d, relative_error * d * jnp.asarray(material_mask, d.dtype))


def band_variance(obs: DispersionObservable, thickness, covariance, *, weights=None, tolerance=1.0) -> Array:
    """Weighted mean of the variance in units of ``tolerance^2``. Pure and differentiable."""
    J = thickness_jacobian(obs, thickness)
    var = jnp.sum((J @ covariance) * J, -1) / tolerance**2
    w = jnp.broadcast_to(1.0 if weights is None else jnp.asarray(weights), var.shape)
    return jnp.sum(w * var) / jnp.sum(w)


def gdd_sigma_penalty(thickness, data) -> Array:
    """:func:`band_variance` as ``fn(params, data)`` with ``data = (observable, covariance, weights, tolerance)``."""
    obs, covariance, weights, tolerance = data
    return band_variance(obs, thickness, covariance, weights=weights, tolerance=tolerance)
