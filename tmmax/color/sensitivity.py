"""How much the colour moves with thickness errors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..manufacturing import monte_carlo, thickness_jacobian
from ..stack import Stack
from ._safe import safe_sqrt
from .difference import delta_E2000_squared, metric_fn
from .stack_color import color_of
from .weights import ColorimetricWeights

__all__ = [
    "ColorMonteCarlo",
    "ColorObservable",
    "ColorSensitivity",
    "Ellipsoid",
    "WorstCase",
    "color_ellipsoid",
    "color_jacobian",
    "color_monte_carlo",
    "color_sensitivity_linear",
    "color_worst_case",
]


@partial(jax.tree_util.register_dataclass, data_fields=["stack", "weights", "angle"], meta_fields=["side", "mode", "polarization"])
@dataclass(frozen=True, eq=False)
class ColorObservable:
    """``thickness (N,) -> Lab (..., 3)``; usable with every function of ``tmmax.manufacturing``."""

    stack: Stack
    weights: ColorimetricWeights
    angle: Array | float = 0.0
    side: str = "front"
    mode: str = "R"
    polarization: str = "u"

    def __call__(self, thickness):
        return color_of(
            self.stack.with_thickness(thickness),
            self.weights,
            angle=self.angle,
            side=self.side,
            mode=self.mode,
            polarization=self.polarization,
        ).Lab


class ColorSensitivity(NamedTuple):
    """First-order effect of thickness errors."""

    Lab: Array  # (..., 3)
    jacobian: Array  # (..., 3, N) per metre
    cov_Lab: Array  # (..., 3, 3)
    rms_dE76: Array
    layer_contribution: Array  # (..., N): size of the error that each layer causes alone
    rms_dE2000: Array


def color_jacobian(obs: ColorObservable, thickness=None, *, mode: str = "fwd") -> Array:
    """``d Lab / d thickness (..., 3, N)`` per metre. Pure."""
    return thickness_jacobian(obs, obs.stack.thickness if thickness is None else thickness, mode=mode)


def color_sensitivity_linear(obs: ColorObservable, *, sigma=None, covariance=None) -> ColorSensitivity:
    """Spread of the colour for independent errors ``sigma (N,)`` in metres, or for a thickness ``covariance (N, N)``. Pure."""
    if (sigma is None) == (covariance is None):
        raise ValueError("give sigma or covariance, exactly one of them")
    d = jnp.asarray(obs.stack.thickness)
    C = jnp.diag(jnp.broadcast_to(jnp.asarray(sigma, d.dtype), d.shape) ** 2) if covariance is None else jnp.asarray(covariance)
    Lab, J = obs(d), color_jacobian(obs)
    cov = J @ C @ jnp.swapaxes(J, -1, -2)
    # metric tensor of CIEDE2000 at this colour: half the Hessian of its square
    flat = Lab.reshape(-1, 3)
    G = 0.5 * jax.vmap(lambda x: jax.jacfwd(jax.jacfwd(lambda y: _smooth_square(x, y)))(x))(flat).reshape(*Lab.shape, 3)
    contribution = safe_sqrt(jnp.sum(J**2, -2)) * jnp.sqrt(jnp.diag(C))
    rms = safe_sqrt(jnp.trace(cov, axis1=-2, axis2=-1))
    return ColorSensitivity(Lab, J, cov, rms, contribution, safe_sqrt(jnp.sum(G * cov, (-2, -1))))


def _smooth_square(x, y):
    """CIEDE2000 squared around ``x``; evaluated at chroma 1 or more, where the hue terms have derivatives."""
    chroma = jnp.sqrt(x[1] ** 2 + x[2] ** 2 + 1e-12)
    push = jnp.where(chroma < 1, 1.0, 0.0)
    offset = jnp.stack([0.0 * push, push, 0.0 * push])
    return delta_E2000_squared(x + offset, y + offset)


class Ellipsoid(NamedTuple):
    """Region that holds a share ``confidence`` of the colours."""

    semi_axes: np.ndarray
    axes: np.ndarray  # columns are directions
    angle_deg: float | None  # tilt of the long axis against a*, for plane="ab"


def color_ellipsoid(cov_Lab, *, confidence: float = 0.95, plane: str = "ab") -> Ellipsoid:
    """Confidence ellipse in the a*, b* plane, or ellipsoid in Lab with ``plane="Lab"`` (host side, for plots)."""
    from scipy.stats import chi2

    cov = np.asarray(cov_Lab, float)
    if plane == "ab":
        cov = cov[1:, 1:]
    elif plane != "Lab":
        raise ValueError(f"plane must be 'ab' or 'Lab', got {plane!r}")
    w, V = np.linalg.eigh(cov)
    w, V = w[::-1], V[:, ::-1]
    size = np.sqrt(np.maximum(w, 0) * chi2.ppf(confidence, len(w)))
    tilt = float(np.rad2deg(np.arctan2(V[1, 0], V[0, 0])) % 180) if plane == "ab" else None
    return Ellipsoid(size, V, tilt)


class ColorMonteCarlo(NamedTuple):
    """Statistics over simulated parts."""

    Lab: Array  # (n, ..., 3)
    dE: Array  # (n, ...) against the nominal colour
    mean: Array
    std: Array
    p50: Array
    p95: Array
    p99: Array
    lab_shift: Array  # mean Lab minus nominal Lab
    yield_: Array | None  # share with dE <= tolerance
    yield_se: Array | None


def color_monte_carlo(
    obs: ColorObservable, error_model, key, *, n_samples: int = 1000, metric="dE2000", tolerance=None, batch_size=1024, **kw
) -> ColorMonteCarlo:
    """Colour spread for an error model of ``tmmax.manufacturing``. ``tolerance`` adds the yield."""
    kw.setdefault("material_ids", obs.stack.layout[1:-1])
    out = monte_carlo(
        obs, obs.stack.thickness, error_model, key, n_samples=n_samples, batch_size=batch_size, quantiles=None, return_samples=True, **kw
    )
    dE = metric_fn(metric)(out.nominal, out.samples)
    p50, p95, p99 = jnp.quantile(dE, jnp.asarray([0.5, 0.95, 0.99], dE.dtype), axis=0)
    good = se = None
    if tolerance is not None:
        good = jnp.mean((dE <= tolerance).astype(dE.dtype), 0)
        se = jnp.sqrt(good * (1 - good) / n_samples)
    return ColorMonteCarlo(out.samples, dE, dE.mean(0), dE.std(0, ddof=1), p50, p95, p99, out.mean - out.nominal, good, se)


class WorstCase(NamedTuple):
    """Largest colour error inside the box ``|delta_d| <= bounds``."""

    dE_max: Array
    delta_d: Array  # (N,) metres
    Lab_worst: Array
    bound: Array  # upper limit of the first-order dE76


def color_worst_case(
    obs: ColorObservable, bounds, *, method: str = "linear_vertices", metric="dE2000", n_starts: int = 8, steps: int = 100, key=None
) -> WorstCase:
    """Search the worst thickness errors within ``bounds (N,)`` metres, for one angle.

    ``"linear_vertices"`` follows the first-order model along the main directions of the colour error; ``"pgd"`` then improves with projected
    gradient steps from there and from random corners (needs ``key``). The answer is a lower limit of the true worst case; ``bound`` is an upper limit
    of its first-order part.
    """
    if method not in ("linear_vertices", "pgd"):
        raise ValueError(f"method must be 'linear_vertices' or 'pgd', got {method!r}")
    d = jnp.asarray(obs.stack.thickness)
    bounds = jnp.broadcast_to(jnp.asarray(bounds, d.dtype), d.shape)
    nominal, J = obs(d), color_jacobian(obs)
    if nominal.ndim != 1:
        raise ValueError("color_worst_case takes one angle; use a number for obs.angle")
    A = J * bounds  # (3, N): effect of the full error of every layer
    distance = metric_fn(metric)
    bound = jnp.sum(safe_sqrt(jnp.sum(A**2, 0)))

    def ascend(sign, _):  # best corner for the direction that the last corner produced
        return jnp.where(A.T @ (A @ sign) >= 0, 1.0, -1.0).astype(d.dtype), None

    seeds = jnp.concatenate([jnp.sign(A) + (A == 0), jnp.sign(jnp.linalg.svd(A, full_matrices=False)[2]) + 0.0])
    seeds = jnp.where(seeds == 0, 1.0, seeds).astype(d.dtype)
    corners = jax.vmap(lambda s: lax.scan(ascend, s, None, length=10)[0])(seeds)
    error = lambda s: distance(nominal, obs(d + s * bounds))  # noqa: E731
    if method == "pgd":
        if key is None:
            raise ValueError("method='pgd' needs a random key")
        extra = jax.random.rademacher(key, (n_starts, d.shape[0]), d.dtype)
        starts = jnp.concatenate([corners, extra])
        slope = jax.grad(lambda s: delta_E2000_squared(nominal, obs(d + s * bounds)))

        def climb(s):
            def step(carry, i):
                s, best_s, best = carry
                g = slope(s)
                g = jnp.where(jnp.isfinite(g), g, 0)
                s = jnp.clip(s + 0.5 * (1 - i / steps) * g / jnp.maximum(jnp.max(jnp.abs(g)), 1e-30), -1, 1)
                value = error(s)
                return (s, jnp.where(value > best, s, best_s), jnp.maximum(value, best)), None

            return lax.scan(step, (s, s, error(s)), jnp.arange(steps))[0][1]

        corners = jnp.concatenate([corners, lax.map(climb, starts)])
    values = lax.map(error, corners)
    s = corners[jnp.argmax(values)]
    return WorstCase(jnp.max(values), s * bounds, obs(d + s * bounds), bound)
