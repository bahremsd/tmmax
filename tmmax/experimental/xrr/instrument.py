"""Resolution and footprint of a reflectometer."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["apply_footprint", "correct_footprint", "footprint_factor", "smear_gaussian"]

FWHM = 2 * np.sqrt(2 * np.log(2))


def smear_gaussian(fn: Callable, params, q, dq, *, n_points: int = 17, width: str = "fwhm", relative: bool = False, q_floor=1e-6) -> Array:
    """Curve ``fn(params, q)`` with a Gaussian resolution, by Gauss-Hermite quadrature.

    ``dq`` is a number or one value per point; ``relative=True`` reads it as ``dq / q``. ``width`` says whether it is the full width at half maximum or the
    standard deviation; files differ. Raise ``n_points`` until sharp fringes no longer change.
    """
    if width not in ("fwhm", "sigma"):
        raise ValueError(f"width must be 'fwhm' or 'sigma', got {width!r}")
    q = jnp.asarray(q)
    sigma = jnp.asarray(dq) * (q if relative else 1) / (FWHM if width == "fwhm" else 1)
    x, w = np.polynomial.hermite.hermgauss(n_points)
    nodes = q[:, None] + np.sqrt(2) * jnp.broadcast_to(sigma, q.shape)[:, None] * jnp.asarray(x, q.dtype)
    values = fn(params, jnp.maximum(jnp.abs(nodes), q_floor).ravel()).reshape(nodes.shape)
    return values @ jnp.asarray(w / np.sqrt(np.pi), q.dtype)


def footprint_factor(alpha, *, sample_length, beam_width, profile: str = "uniform") -> Array:
    """Share of the beam that hits the sample at the grazing angle ``alpha``; ``beam_width`` is the full width (``"uniform"``) or the FWHM (``"gauss"``)."""
    ratio = sample_length * jnp.sin(jnp.asarray(alpha)) / beam_width
    if profile == "uniform":
        return jnp.minimum(1.0, ratio)
    if profile == "gauss":
        return jax.scipy.special.erf(np.sqrt(np.log(2)) * ratio)
    raise ValueError(f"profile must be 'uniform' or 'gauss', got {profile!r}")


def apply_footprint(R, alpha, **kw) -> Array:
    """Reflectivity as measured with a beam that is wider than the sample."""
    return jnp.asarray(R) * footprint_factor(alpha, **kw)


def correct_footprint(R, alpha, **kw) -> Array:
    """Undo the footprint in measured data; noise at small angles grows as well."""
    return jnp.asarray(R) / footprint_factor(alpha, **kw)
