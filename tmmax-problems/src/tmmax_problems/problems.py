"""Four problems. All but the solar cell use constant indices, so that other programs can repeat them exactly."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from tmmax import make_stack, spectrum, tabulate
from tmmax.pv import Q, photon_weights, to_mA_per_cm2

from .types import BenchmarkProblem

__all__ = ["PROBLEMS", "ar_coating_glass", "bragg_mirror", "notch_filter", "pv_ar_coating"]


class Band(NamedTuple):
    wavelengths: Array
    angles: Array


def _mean_reflectance(stack, band):
    R = spectrum(stack, band.wavelengths, band.angles, polarization="u").R
    return R.mean(), {"mean_R": R.mean(), "max_R": R.max()}


def _mean_transmittance(stack, band):
    s = spectrum(stack, band.wavelengths, band.angles)
    return 1 - s.R.mean(), {"mean_R": s.R.mean(), "min_R": s.R.min()}


def _notch(stack, data):
    T = spectrum(stack, data[0]).T[0]
    inside, outside = data[1], 1 - data[1]
    error = inside * jnp.maximum(T - 0.01, 0) ** 2 / 0.01**2 + outside * jnp.maximum(0.9 - T, 0) ** 2 / 0.05**2
    mean = lambda w: jnp.sum(w * T) / jnp.sum(w)
    return jnp.mean(error), {"mean_T_notch": mean(inside), "mean_T_outside": mean(outside)}


def _current_loss(stack, data):
    s = spectrum(stack, data[0])
    lost = to_mA_per_cm2(Q * jnp.sum(data[1] * s.R[0]))
    return lost, {"reflection_loss_mA_cm2": lost, "mean_R": s.R.mean()}


def _limits(n, low, high):
    return jnp.full(n, low), jnp.full(n, high)


def bragg_mirror(*, n_layers: int = 20) -> BenchmarkProblem:
    """Highest mean reflectance from 500 to 600 nm with indices 2.35 and 1.45 on glass. The quarter-wave stack is a good known answer, not the best one."""
    template = make_stack([1.0, *[2.35, 1.45] * (n_layers // 2), *[2.35] * (n_layers % 2), 1.52], np.full(n_layers, 80e-9))
    return BenchmarkProblem(
        "bragg_mirror",
        template,
        _mean_transmittance,
        Band(jnp.linspace(500e-9, 600e-9, 41), jnp.zeros(1)),
        *_limits(n_layers, 20e-9, 200e-9),
        1000,
        "maximize the mean reflectance between 500 and 600 nm",
    )


def ar_coating_glass(*, band=(400e-9, 700e-9), n_layers: int = 4) -> BenchmarkProblem:
    """Lowest mean reflectance of glass at 0 and 30 degrees with indices 2.3 and 1.38."""
    layers = [2.3, 1.38] * (n_layers // 2) if n_layers % 2 == 0 else [1.38, *[2.3, 1.38] * (n_layers // 2)]
    template = make_stack([1.0, *layers[::-1], 1.52], np.full(n_layers, 50e-9))
    return BenchmarkProblem(
        "ar_coating_glass",
        template,
        _mean_reflectance,
        Band(jnp.linspace(*band, 61), jnp.deg2rad(jnp.array([0.0, 30.0]))),
        *_limits(n_layers, 5e-9, 200e-9),
        500,
        "minimize the mean reflectance over the band at 0 and 30 degrees, unpolarized",
    )


def notch_filter(*, center=550e-9, width=40e-9, n_layers: int = 30) -> BenchmarkProblem:
    """T below 0.01 in the notch and above 0.9 elsewhere between 450 and 650 nm, with indices 1.8 and 1.45."""
    wl = np.linspace(450e-9, 650e-9, 101)
    distance = np.abs(wl - center)
    keep = (distance <= width / 2) | (distance >= width)  # the edges are free
    wl = wl[keep]
    inside = jnp.asarray((np.abs(wl - center) <= width / 2).astype(float))
    template = make_stack([1.0, *([1.8, 1.45] * n_layers)[:n_layers], 1.52], np.full(n_layers, 90e-9))
    return BenchmarkProblem(
        "notch_filter",
        template,
        _notch,
        (jnp.asarray(wl, inside.dtype), inside),
        *_limits(n_layers, 20e-9, 400e-9),
        5000,
        "mean square violation in units of 0.01 in the notch and 0.05 outside",
    )


def pv_ar_coating(*, n_layers: int = 2) -> BenchmarkProblem:
    """Photocurrent that silicon loses by reflection between 300 and 1100 nm, with MgF2 on silicon nitride (or a stack of both)."""
    wl = np.linspace(300e-9, 1100e-9, 161)
    layers = (["MgF2_Dodge1984_o", "Si3N4_Luke2015"] * n_layers)[:n_layers]
    template = tabulate(make_stack(["Air", *layers, "Si_Green2008"], np.full(n_layers, 70e-9)), wl)
    return BenchmarkProblem(
        "pv_ar_coating",
        template,
        _current_loss,
        (jnp.asarray(wl), photon_weights(wl)),
        *_limits(n_layers, 5e-9, 200e-9),
        300,
        "minimize the current lost by reflection under AM1.5G in mA/cm2",
    )


PROBLEMS = {"bragg_mirror": bragg_mirror, "ar_coating_glass": ar_coating_glass, "notch_filter": notch_filter, "pv_ar_coating": pv_ar_coating}
