"""Instrument and sample effects: thickness non-uniformity, bandwidth and angular spread.

Each wrapper averages the intensities ``R_pp, R_ss, X_ps`` of a forward model. Never average Psi or Delta. Wrappers nest in any order
and share the signature ``forward(stack, wl, angles, **widths) -> PolarizedIntensities``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..measurement.quadrature import FWHM_PER_SIGMA, unit_nodes, weighted_average
from ..stack import Stack
from .incoherent import incoherent_intensities
from .quantities import NCS, PolarizedIntensities, degree_of_polarization, ncs_from_intensities

__all__ = [
    "measured_ncs",
    "stack_intensities",
    "with_angle_spread",
    "with_bandwidth",
    "with_thickness_nonuniformity",
]


def stack_intensities(stack: Stack, wl, angles, *, xi=None, backside_fraction=1.0) -> PolarizedIntensities:
    """The ideal forward model, for coherent stacks and for stacks with thick layers."""
    return incoherent_intensities(stack, wl, angles, xi=xi, backside_fraction=backside_fraction)


def _average(one, nodes):
    x, w = nodes
    return weighted_average(jax.vmap(one)(jnp.asarray(x, jnp.result_type(float))), w)


def with_thickness_nonuniformity(forward, *, n_nodes: int = 9, distribution: str = "gaussian", layers=None):
    """Average over a relative thickness spread ``thickness_sigma`` (standard deviation, scalar or ``(N,)``).

    All marked layers scale together. ``layers=None`` marks every coherent layer; thick incoherent layers never change.
    """
    nodes = unit_nodes(n_nodes, distribution)

    def wrapped(stack, wl, angles, *, thickness_sigma=0.0, **kw):
        flags = np.array(stack.incoherent or (False,) * stack.n_layers, bool)
        mask = ~flags if layers is None else np.isin(np.arange(stack.n_layers), layers) & ~flags
        spread = jnp.asarray(mask, stack.thickness.dtype) * thickness_sigma
        return _average(lambda x: forward(stack.with_thickness(stack.thickness * (1 + spread * x)), wl, angles, **kw), nodes)

    return wrapped


def with_bandwidth(forward, *, n_nodes: int = 7, shape: str = "gaussian"):
    """Average over the bandwidth ``bandwidth_fwhm`` in metres; the materials are evaluated at every shifted wavelength."""
    nodes = unit_nodes(n_nodes, shape)
    per_sigma = FWHM_PER_SIGMA if shape == "gaussian" else float(np.sqrt(12))

    def wrapped(stack, wl, angles, *, bandwidth_fwhm=0.0, **kw):
        wl = jnp.atleast_1d(jnp.asarray(wl))
        return _average(lambda x: forward(stack, wl + x * bandwidth_fwhm / per_sigma, angles, **kw), nodes)

    return wrapped


def with_angle_spread(forward, *, n_nodes: int = 7, shape: str = "uniform"):
    """Average over an in-plane angular spread ``aoi_spread``: the full width in radians (FWHM for ``"gaussian"``)."""
    nodes = unit_nodes(n_nodes, shape)
    per_sigma = FWHM_PER_SIGMA if shape == "gaussian" else float(np.sqrt(12))

    def wrapped(stack, wl, angles, *, aoi_spread=0.0, **kw):
        angles = jnp.atleast_1d(jnp.asarray(angles))
        return _average(lambda x: forward(stack, wl, angles + x * aoi_spread / per_sigma, **kw), nodes)

    return wrapped


def measured_ncs(x: PolarizedIntensities) -> tuple[NCS, jax.Array]:
    """``((N, C, S), P)`` of averaged intensities."""
    n = ncs_from_intensities(x)
    return n, degree_of_polarization(n)
