"""External and internal quantum efficiency."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..fields import AbsorptionCoefficients, integrate_absorption
from .collection import ConstantCollection
from .photocurrent import Q, active_mask, check_absorption, photon_weights

__all__ = ["QuantumEfficiency", "apparent_iqe", "current_from_eqe", "eqe", "iqe_from_measured_eqe"]


class QuantumEfficiency(NamedTuple):
    """All spectra are ``(n_angles, n_wl)``."""

    wavelength: Array  # (n_wl,) metres
    eqe: Array  # collected electrons per incident photon
    iqe: Array  # collected electrons per photon absorbed in the active layers; 0 where nothing is absorbed
    a_active: Array  # absorptance of the active layers


def _divide(a, b):
    ok = b > 0
    return jnp.where(ok, a / jnp.where(ok, b, 1), 0)


def eqe(absorption, wavelength, *, active_layers, collection=None) -> QuantumEfficiency:
    """External quantum efficiency of the active layers.

    ``absorption`` is a ``LayerAbsorption`` or ``AbsorptionCoefficients``. A depth-dependent ``collection`` model needs the
    coefficients (``tmmax.fields.absorption_coefficients``); for unpolarized light average the results of s and p.
    ``collection`` is ``None`` (every carrier is collected), one model, or one model per active layer.
    """
    layers = (active_layers,) if isinstance(active_layers, int) else tuple(active_layers)
    coeffs = absorption if isinstance(absorption, AbsorptionCoefficients) else None
    A = integrate_absorption(coeffs) if coeffs is not None else check_absorption(absorption).A
    active_mask(layers, A.shape[-1])  # index check
    models = collection if isinstance(collection, (tuple, list)) else (collection,) * len(layers)
    if len(models) != len(layers):
        raise ValueError(f"collection needs one model per active layer ({len(layers)}), got {len(models)}")
    total, a_active = 0.0, 0.0
    for j, model in zip(layers, models):
        a_active = a_active + A[..., j]
        if model is None:
            total = total + A[..., j]
        elif isinstance(model, ConstantCollection):
            total = total + model.eta * A[..., j]
        elif coeffs is None:
            raise TypeError("a depth-dependent collection model needs absorption_coefficients(), not layer_absorption()")
        else:
            total = total + model.weighted_integral(coeffs, j)
    return QuantumEfficiency(jnp.asarray(wavelength), total, _divide(total, a_active), a_active)


def iqe_from_measured_eqe(eqe_measured, a_active) -> Array:
    """Internal quantum efficiency from a measured EQE and the calculated absorptance of the active layers."""
    return _divide(jnp.asarray(eqe_measured), jnp.asarray(a_active))


def apparent_iqe(eqe_measured, R) -> Array:
    """``EQE / (1 - R)``. Too small whenever electrodes or other layers absorb light; prefer
    :func:`iqe_from_measured_eqe`."""
    return _divide(jnp.asarray(eqe_measured), 1 - jnp.asarray(R))


def current_from_eqe(eqe_values, wavelength, *, spectrum=None) -> Array:
    """Short-circuit current in A/m^2 of an EQE spectrum ``(..., n_wl)``."""
    return Q * jnp.asarray(eqe_values) @ photon_weights(wavelength, spectrum)
