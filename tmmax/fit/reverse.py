"""What was really deposited: thickness and index errors of a coating from its measured spectra.

The unknowns are relative thickness errors per layer, one thickness factor per material (tooling) and one index offset per material. The error model of
the machine enters as a prior, because a few spectra rarely fix every layer alone.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import Stack, spectrum
from ..materials import nk
from ..optim import Param, covariance, make_space
from ..optim.lm import levenberg_marquardt
from ..ultrafast import dispersion_at, wavelength_to_omega

__all__ = [
    "Measured",
    "RevEngResult",
    "ShiftedIndex",
    "high_correlation",
    "identifiability_report",
    "produced_stack",
    "remove_offset",
    "reverse_engineer",
]

QUANTITIES = ("R", "T", "A", "GD", "GDD")


@partial(jax.tree_util.register_dataclass, data_fields=["material", "dn"], meta_fields=[])
@dataclass(frozen=True, eq=False)
class ShiftedIndex:
    """``n + dn`` with unchanged ``k``."""

    material: Any
    dn: Any = 0.0


@nk.register
def _(m: ShiftedIndex, wavelength_m):
    return nk(m.material, wavelength_m) + m.dn


@partial(
    jax.tree_util.register_dataclass, data_fields=["wavelengths", "values", "sigma", "angle"], meta_fields=["quantity", "polarization", "free_offset"]
)
@dataclass(frozen=True, eq=False)
class Measured:
    """One measured curve ``values (n_wl,)`` with its standard deviation ``sigma``.

    ``quantity``: ``"R"``, ``"T"``, ``"A"``, ``"GD"`` (fs) or ``"GDD"`` (fs^2) of the reflected light. ``free_offset`` removes an unknown constant, which
    interferometers leave in the group delay.
    """

    wavelengths: Any
    values: Any
    sigma: Any
    quantity: str = "R"
    polarization: str = "u"
    angle: Any = 0.0
    free_offset: bool = False


class RevEngResult(NamedTuple):
    """``params`` holds ``layer (N,)``, ``scale (M,)`` and ``dn (M,)``; ``names`` lists the free ones in the order of the matrices."""

    params: dict
    thickness: Array  # (N,) produced thicknesses in metres
    stack: Stack
    names: tuple[str, ...]
    values: Array  # (P,) free parameters
    standard_error: Array  # (P,) data and prior together
    correlation: Array  # (P, P)
    information_data: Array  # (P, P) J^T J of the data alone
    prior_share: Array  # (P,) 1: only the prior decided this value, 0: only the data
    chi2: Array  # of the data
    n_data: int


def produced_stack(nominal: Stack, params: dict) -> Stack:
    """The design with the errors ``layer``, ``scale`` and ``dn`` applied. ``nominal`` must hold ``ShiftedIndex`` slots. Pure."""
    ids = nominal.layout[1:-1]
    d = nominal.thickness * (1 + params["layer"]) * (1 + params["scale"][ids])
    return nominal.with_thickness(d).with_materials([dataclasses.replace(m, dn=params["dn"][i]) for i, m in enumerate(nominal.materials)])


def remove_offset(residual, weights) -> Array:
    """Subtract the weighted mean: the best constant offset in closed form."""
    return residual - jnp.sum(weights * residual) / jnp.sum(weights)


def _model(stack, m: Measured, measurement):
    if m.quantity in ("GD", "GDD"):
        pol = "s" if m.polarization == "u" else m.polarization
        out = dispersion_at(
            stack,
            wavelength_to_omega(jnp.asarray(m.wavelengths)),
            angles=jnp.atleast_1d(jnp.asarray(m.angle)),
            polarization=pol,
            orders=(1,) if m.quantity == "GD" else (1, 2),
        )
        return (out.gd if m.quantity == "GD" else out.gdd)[0]
    solve = spectrum if measurement is None else measurement
    return getattr(solve(stack, m.wavelengths, jnp.atleast_1d(jnp.asarray(m.angle)), polarization=m.polarization), m.quantity)[0]


def _data_residuals(params, data):
    nominal, measured, _, measurement = data
    stack = produced_stack(nominal, params)
    rows = []
    for m in measured:
        gap = _model(stack, m, measurement) - m.values
        if m.free_offset:
            gap = remove_offset(gap, 1 / jnp.asarray(m.sigma) ** 2 * jnp.ones_like(gap))
        rows.append(gap / m.sigma)
    return jnp.concatenate(rows)


def _residuals(params, data):
    sigma = data[2]
    prior = [params[key].ravel() / jnp.where(sigma[key] > 0, sigma[key], 1) * (sigma[key] > 0) for key in ("layer", "scale", "dn")]
    return jnp.concatenate([_data_residuals(params, data), *prior])


@partial(jax.jit, static_argnames=("max_steps",))
def _fit(start, data, space, max_steps):
    out = levenberg_marquardt(_residuals, start, data, space=space, max_steps=max_steps)
    return out, covariance(_residuals, out.params, data, space=space, absolute_sigma=True), _information(out.params, data)


def _information(params, data):
    J = jax.jacfwd(_data_residuals)(params, data)
    return jnp.concatenate([J["layer"], J["scale"], J["dn"]], axis=1), _data_residuals(params, data)


def reverse_engineer(
    nominal: Stack,
    measured: Sequence[Measured],
    *,
    layer_sigma=0.01,
    scale_sigma=0.02,
    index_sigma=0.0,
    fixed_materials: Sequence[int] = (),
    measurement=None,
    max_steps: int = 60,
) -> RevEngResult:
    """Find the produced coating near the design ``nominal`` (host side).

    Arguments
    ---------
    layer_sigma, scale_sigma, index_sigma:
        Expected size (one standard deviation) of the relative error per layer, of the relative thickness error per material and of the index
        offset per material. 0 switches a kind of error off. Each may be an array.
    fixed_materials:
        Material slots without index offset. The outer media never get one.
    measurement:
        ``measurement(stack, wavelengths, angles, polarization=...)`` replaces ``spectrum``, for example a model with angle spread and bandwidth.
        Without it an instrument effect ends up as a thickness error.
    """
    bad = [m.quantity for m in measured if m.quantity not in QUANTITIES]
    if bad or not measured:
        raise ValueError(f"every measurement needs a quantity out of {QUANTITIES}, got {bad or 'no measurement'}")
    n, slots, dtype = nominal.n_layers, len(nominal.materials), jnp.result_type(float)
    ids = np.asarray(nominal.layout)
    deposited = np.isin(np.arange(slots), ids[1:-1])
    index_ok = deposited & ~np.isin(np.arange(slots), [ids[0], ids[-1], *fixed_materials])
    sigma = {
        "layer": np.broadcast_to(np.asarray(layer_sigma, float), (n,)).copy(),
        "scale": np.where(deposited, np.broadcast_to(np.asarray(scale_sigma, float), (slots,)), 0.0),
        "dn": np.where(index_ok, np.broadcast_to(np.asarray(index_sigma, float), (slots,)), 0.0),
    }
    start = {key: jnp.zeros(s.shape, dtype) for key, s in sigma.items()}
    specs = {key: Param(fixed=s <= 0, scale=np.where(s > 0, s, 1.0)) for key, s in sigma.items()}
    space = make_space(start, specs)
    stack = nominal.with_materials([ShiftedIndex(m, jnp.zeros((), dtype)) for m in nominal.materials])
    measurement = None if measurement is None else jax.tree_util.Partial(measurement)
    data = stack, tuple(measured), {key: jnp.asarray(s, dtype) for key, s in sigma.items()}, measurement
    out, cov, (J, r) = _fit(start, data, space, max_steps)
    free = np.concatenate([sigma[key] > 0 for key in ("layer", "scale", "dn")])
    names = [*(f"layer {i}" for i in range(n)), *(f"scale {i}" for i in range(slots)), *(f"dn {i}" for i in range(slots))]
    J = J[:, free]
    keys = sorted(sigma)  # the covariance follows the pytree order of the parameters
    offsets = np.cumsum([0, *(sigma[key].size for key in keys)])
    place = np.concatenate([np.arange(offsets[keys.index(key)], offsets[keys.index(key) + 1]) for key in ("layer", "scale", "dn")])[free]
    C = cov.cov_x[np.ix_(place, place)]
    se = jnp.sqrt(jnp.diag(C))
    prior = jnp.asarray(np.concatenate([sigma[key] for key in ("layer", "scale", "dn")])[free], dtype)
    produced = produced_stack(stack, out.params)
    values = jnp.concatenate([out.params[key] for key in ("layer", "scale", "dn")])[free]
    return RevEngResult(
        out.params,
        produced.thickness,
        produced,
        tuple(np.asarray(names)[free].tolist()),
        values,
        se,
        C / se[:, None] / se[None, :],
        J.T @ J,
        jnp.clip((se / prior) ** 2, 0, 1),
        jnp.sum(r**2),
        int(r.shape[0]),
    )


def high_correlation(correlation, rho_max: float = 0.95) -> Array:
    """``(P, P)`` bool: pairs of parameters that the data cannot tell apart."""
    c = jnp.asarray(correlation)
    return (jnp.abs(c) > rho_max) & ~jnp.eye(c.shape[0], dtype=bool)


def identifiability_report(result: RevEngResult, *, rho_max: float = 0.95) -> list[str]:
    """Sentences about values that the data did not decide (host side): the prior did, or only a combination is known."""
    out = [f"{name}: the prior decided this value ({float(s):.0%})" for name, s in zip(result.names, result.prior_share) if s > 0.9]
    info = np.asarray(result.information_data)
    size = np.sqrt(np.maximum(np.diag(info), 1e-300))
    alike = info / size[:, None] / size[None, :]  # cosine between the changes that two parameters make in the data
    for i, j in np.argwhere(np.triu(np.abs(alike) > rho_max, 1)):
        out.append(
            f"{result.names[i]} and {result.names[j]} change the data in the same way (similarity {alike[i, j]:+.3f}); measure another angle or quantity"
        )
    return out
