"""Windows: transmittance, solar factor and colours in the style of EN 410 and ISO 9050.

These are not certified values. The constants of the standards are parameters of :class:`GlazingSetup`; check them against the edition you need.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...api import spectrum
from ...color.photometry import photometric_weights, solar_weights, uv_weights, weighted_average
from ...color.stack_color import color_of
from ...color.weights import ColorimetricWeights, make_colorimetric_weights
from ...fields import layer_absorption
from ...materials import in_range
from ...spectra import uniform_grid
from ...stack import Stack, reverse_stack

__all__ = ["GlazingReport", "GlazingSetup", "check_glazing_range", "glazing_report", "glazing_setup", "inward_fractions"]


class GlazingSetup(NamedTuple):
    """Grid, weights and heat-transfer constants in W m^-2 K^-1 (as quoted for EN 410:2011; not checked against the standard)."""

    wavelengths: Array
    color: ColorimetricWeights
    w_visible: Array
    w_solar: Array
    w_uv: Array
    h_outside: Array | float = 23.0
    h_inside_convection: Array | float = 3.6
    h_inside_radiation: Array | float = 4.4  # for a surface with emissivity eps_ref
    eps_ref: Array | float = 0.837


class GlazingReport(NamedTuple):
    """Arrays ``(n_angles,)`` unless noted. Front is the first medium of the stack: outdoors."""

    angles: Array
    tau_v: Array
    rho_v_front: Array
    rho_v_back: Array
    tau_uv: Array
    tau_e: Array
    rho_e_front: Array
    rho_e_back: Array
    alpha_e: Array
    alpha_pane: Array  # (n_angles, n_panes)
    g_value: Array  # the standards define it at normal incidence
    Lab_T: Array  # (n_angles, 3)
    Lab_front: Array
    Lab_back: Array


def glazing_setup(wavelengths=None, *, illuminant="D65", observer="CIE1931_2", step=5e-9, **constants) -> GlazingSetup:
    """Weights on 300 to 2500 nm (host side); ``constants`` replace the heat-transfer fields."""
    wl = np.asarray(uniform_grid(300e-9, 2500e-9, step) if wavelengths is None else wavelengths, float)
    return GlazingSetup(
        jnp.asarray(wl, float),
        make_colorimetric_weights(wl, extrapolation="zero", illuminant=illuminant, observer=observer),
        photometric_weights(wl, illuminant=illuminant),
        solar_weights(wl),
        uv_weights(wl),
        **constants,
    )


def inward_fractions(setup: GlazingSetup, h_inside, h_gap, n_panes: int) -> Array:
    """Share of the heat absorbed in each pane that flows indoors, ``(n_panes,)``, from thermal resistances in series. Pure."""
    gaps = 1 / jnp.asarray(h_gap if n_panes > 1 else jnp.zeros(0)).reshape(n_panes - 1)
    before = jnp.concatenate([jnp.zeros(1), jnp.cumsum(gaps)])
    R_out = 1 / setup.h_outside + before
    R_in = 1 / jnp.asarray(h_inside) + before[-1] - before
    return R_out / (R_out + R_in)


def _pane_of_layer(stack, pane_layers):
    """Pane number per layer, -1 for a gas gap: thick layers that are not glass separate the panes."""
    flags = stack.incoherent or (False,) * stack.n_layers
    if not pane_layers or any(not flags[j] for j in pane_layers):
        raise ValueError("pane_layers must name the thick (incoherent) glass layers")
    number, out = 0, []
    for j in range(stack.n_layers):
        if flags[j] and j not in pane_layers:
            out.append(-1)
            number += 1
        else:
            out.append(number)
    if number + 1 != len(pane_layers):
        raise ValueError(f"{len(pane_layers)} panes need {len(pane_layers) - 1} gaps, but the stack has {number}")
    return np.array(out)


@partial(jax.jit, static_argnames=("pane_layers", "polarization"))
def glazing_report(
    stack: Stack, setup: GlazingSetup, *, pane_layers: tuple, angles=(0.0,), emissivity_inside=0.837, h_gap=None, polarization="u"
) -> GlazingReport:
    """Light and solar numbers of a glazing. Pure.

    ``pane_layers`` lists the glass sheets (layer numbers from 0); other thick layers are gas gaps, and coatings belong to the pane they sit on.
    ``h_gap`` is the heat conductance of every gap in W m^-2 K^-1 (EN 673), required for more than one pane.
    """
    owner = _pane_of_layer(stack, pane_layers)
    n = len(pane_layers)
    if n > 1 and h_gap is None:
        raise ValueError("h_gap is needed for more than one pane")
    angles = jnp.atleast_1d(jnp.asarray(angles, float))
    wl, back = setup.wavelengths, reverse_stack(stack)
    front = layer_absorption(stack, wl, angles, polarization=polarization)
    R_back = spectrum(back, wl, angles, polarization=polarization).R
    per_layer = jnp.einsum("awj,w->aj", front.A, setup.w_solar)
    alpha_pane = jnp.stack([per_layer[:, np.flatnonzero(owner == p)].sum(-1) for p in range(n)], -1)
    h_inside = setup.h_inside_convection + setup.h_inside_radiation * emissivity_inside / setup.eps_ref
    tau_e = weighted_average(front.T, setup.w_solar)
    lab = lambda s, mode: color_of(s, setup.color, mode=mode, angle=angles, polarization=polarization).Lab  # noqa: E731
    return GlazingReport(
        angles,
        weighted_average(front.T, setup.w_visible),
        weighted_average(front.R, setup.w_visible),
        weighted_average(R_back, setup.w_visible),
        weighted_average(front.T, setup.w_uv),
        tau_e,
        weighted_average(front.R, setup.w_solar),
        weighted_average(R_back, setup.w_solar),
        alpha_pane.sum(-1),
        alpha_pane,
        tau_e + alpha_pane @ inward_fractions(setup, h_inside, h_gap, n),
        lab(stack, "T"),
        lab(stack, "R"),
        lab(back, "R"),
    )


def check_glazing_range(stack: Stack, setup: GlazingSetup) -> list[str]:
    """Messages about materials without data in 300 to 2500 nm (host side)."""
    out = []
    for i in sorted(set(np.asarray(stack.layout).tolist())):
        ok = np.asarray(in_range(stack.materials[i], setup.wavelengths))
        if not ok.all():
            wl = np.asarray(setup.wavelengths, float)[~ok] * 1e9
            name = getattr(getattr(stack.materials[i], "meta", None), "name", "") or f"material {i}"
            out.append(f"{name} has no data at {wl.min():.0f} to {wl.max():.0f} nm; the nearest value is used")
    return out
