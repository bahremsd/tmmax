"""From ``tmmax.io.Measurement`` to the arrays a fit needs."""

from __future__ import annotations

import jax.numpy as jnp

from ..ellipsometry import ncs_sigma
from .types import FitData

__all__ = ["check_measurement", "to_fit_data"]


def to_fit_data(m) -> FitData:
    """The arrays of a measurement. Psi and Delta become N, C, S with propagated errors (fit them with ``"NCS"``)."""
    if m.quantity != "psi_delta":
        return FitData(m.wavelength, m.angle, m.y, m.sigma)
    psi, delta = m.y
    y = jnp.stack([jnp.cos(2 * psi), jnp.sin(2 * psi) * jnp.cos(delta), jnp.sin(2 * psi) * jnp.sin(delta)])
    sigma = jnp.stack(ncs_sigma(psi, delta, *m.sigma))
    return FitData(m.wavelength, m.angle, y, jnp.maximum(sigma, 1e-3 * jnp.max(sigma)))


def check_measurement(model, m) -> None:
    """Raise if a model was made for another kind of measurement."""
    expected = "NCS" if m.quantity == "psi_delta" else m.quantity
    if model.label in ("R", "T", "A", "RT", "NCS") and model.label != expected:
        raise ValueError(f"the model predicts {model.label!r} but the measurement holds {m.quantity!r}; use quantity={expected!r}")
    if expected != "NCS" and model.polarization != m.polarization:
        raise ValueError(f"the model uses polarization {model.polarization!r} but the measurement {m.polarization!r}")
    if model.paired != (m.layout == "paired"):
        raise ValueError(f"the measurement has layout {m.layout!r}: use make_model(..., paired={m.layout == 'paired'})")
