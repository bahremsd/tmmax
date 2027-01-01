"""Electric-field tools for laser coatings: interface fields, the peak in every layer and an objective term.

``|E|^2`` is relative to the incident field. It is the relevant number for femtosecond damage; for longer pulses the
absorbed power per depth may matter more. Nothing here predicts a damage threshold.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .. import units
from ..api import tabulate
from ..optim.terms import smooth_max as _soft_max
from ..stack import Stack
from .waves import IntensityForm, intensity_form, over_polarization, solve_waves

__all__ = [
    "InterfaceFields",
    "LayerPeaks",
    "absolute_field",
    "high_index_peak_fraction",
    "interface_field_intensity",
    "layer_peak_intensity",
    "lidt_term",
    "smooth_max",
]


class InterfaceFields(NamedTuple):
    """``|E|^2`` on both sides of every interface (they differ for p polarization)."""

    z: Array  # (N+1,) metres
    before: Array  # (n_angles, n_wl, N+1) just above the interface
    after: Array  # just below it


class LayerPeaks(NamedTuple):
    """Largest ``|E|^2`` inside every layer."""

    peak: Array  # (n_angles, n_wl, N)
    z_peak: Array  # depth from the top of the layer, metres


def _value(form: IntensityForm, d, u):
    phase = form.beta2 * (u - d / 2)
    wave = form.cross.real * jnp.cos(phase) - form.cross.imag * jnp.sin(phase)
    return form.forward * jnp.exp(-form.kappa2 * u) + form.backward * jnp.exp(-form.kappa2 * (d - u)) + wave


def _solve(stack, wavelengths, angles, xi, pol):
    if any(stack.incoherent):
        raise ValueError("peak fields need a fully coherent stack")
    w = solve_waves(stack, wavelengths, angles, xi=xi, polarization=pol)
    return w, intensity_form(w, stack.thickness, pol)


@partial(jax.jit, static_argnames=("polarization",))
def interface_field_intensity(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s"):
    """``|E|^2`` just above and just below each of the ``N+1`` interfaces."""

    def one(pol):
        w, form = _solve(stack, wavelengths, angles, xi, pol)
        d = stack.thickness
        top, bottom = _value(form, d, jnp.zeros_like(d)), _value(form, d, d)

        def side(a, b, medium):  # half-space field of the forward wave a and the backward wave b
            if pol == "s":
                return jnp.abs(a + b) ** 2
            n, q = w.nk[..., medium], w.q[..., medium]
            return jnp.abs((a - b) * q / n) ** 2 + jnp.abs((a + b) * w.xi / n) ** 2

        first, last = side(jnp.ones_like(w.r), w.r, 0), side(w.t, jnp.zeros_like(w.t), -1)
        z = jnp.concatenate([jnp.zeros(1, d.dtype), jnp.cumsum(d)])
        return InterfaceFields(z, jnp.concatenate([first[..., None], bottom], -1), jnp.concatenate([top, last[..., None]], -1))

    return over_polarization(one, polarization, average=False)


def _first_crest(form, d):
    """First depth in ``[0, d]`` where the standing-wave term is largest, and whether there is one."""
    # cross term |c| cos(beta2 (u - d/2) + phi) is largest where its argument is a multiple of 2 pi
    safe = jnp.where(jnp.abs(form.cross) > 0, form.cross, 1.0)
    phi = jnp.arctan2(safe.imag, safe.real)
    ok = form.beta2 > 0
    beta2 = jnp.where(ok, form.beta2, 1.0)
    start = phi - beta2 * d / 2
    m = jnp.ceil(jax.lax.stop_gradient(start) / (2 * jnp.pi))
    u = (2 * jnp.pi * m - start) / beta2
    inside = ok & (u >= 0) & (u <= d)
    return jnp.where(inside, u, 0.0), inside


def _peaks(form, d, refine_points, method):
    d = jnp.asarray(d)
    crest, inside = _first_crest(form, d)
    candidates = [jnp.zeros_like(crest), jnp.broadcast_to(d, crest.shape), crest]
    if method != "analytic":
        grid = [d * (i + 0.5) / refine_points for i in range(refine_points)]
        samples = jnp.stack([_value(form, d, u) for u in grid], -1)
        best = jnp.argmax(samples, -1)
        step = d / refine_points
        u = step * (best + 0.5)
        lo, mid, hi = (_value(form, d, jnp.clip(u + k * step, 0, d)) for k in (-1, 0, 1))
        curve = lo - 2 * mid + hi
        shift = jnp.where(curve < 0, 0.5 * (lo - hi) / jnp.where(curve < 0, curve, 1), 0)
        candidates.append(jnp.clip(u + jnp.clip(shift, -1, 1) * step, 0, d))
    where = jnp.stack(candidates, -1)
    values = jnp.stack([_value(form, d, u) for u in candidates], -1)
    i = jnp.argmax(jax.lax.stop_gradient(values), -1)[..., None]
    return LayerPeaks(*(jnp.take_along_axis(x, i, -1)[..., 0] for x in (values, where)))


@partial(jax.jit, static_argnames=("polarization", "refine_points", "method"))
def layer_peak_intensity(stack: Stack, wavelengths, angles=None, *, xi=None, polarization="s", refine_points=64, method="auto"):
    """Largest ``|E|^2`` and its depth in every layer. Exact in lossless layers.

    ``method="auto"`` adds ``refine_points`` samples with a parabolic refinement for absorbing layers;
    ``"analytic"`` skips them. ``"u"`` is refused: the peak of an average is not the average of the peaks.
    """
    if method not in ("auto", "analytic", "sampled"):
        raise ValueError(f"method must be 'auto', 'analytic' or 'sampled', got {method!r}")

    def one(pol):
        _, form = _solve(stack, wavelengths, angles, xi, pol)
        return _peaks(form, stack.thickness, refine_points, method)

    return over_polarization(one, polarization, average=False)


def high_index_peak_fraction(peaks, high) -> Array:
    """``max(peak in the marked layers) / max(peak in all layers)``, in ``[0, 1]``. ``high`` is ``(N,)`` bool."""
    peaks = jnp.asarray(peaks)
    return jnp.max(jnp.where(jnp.asarray(high), peaks, 0), -1) / jnp.max(peaks, -1)


def smooth_max(x, *, temperature, axis=-1, where=None) -> Array:
    """``temperature * log(sum(exp(x / temperature)))``: between ``max`` and ``max + temperature log n``."""
    return _soft_max(x, 1 / temperature, axis, where=where)


def lidt_term(stack: Stack, wavelengths, angles=None, *, polarization="s", layers=None, temperature=0.05, refine_points=32):
    """Objective term ``fn(thickness, data) -> scalar``: the soft maximum of the peak fields, to be minimised.

    ``layers`` is an optional ``(N,)`` bool mask of the vulnerable layers. Returns ``(fn, data)``.
    """
    mask = jnp.ones(stack.n_layers, bool) if layers is None else jnp.asarray(layers, bool)
    data = {"stack": tabulate(stack, wavelengths), "wl": jnp.atleast_1d(jnp.asarray(wavelengths)), "angles": angles, "mask": mask}

    def fn(thickness, data):
        peaks = layer_peak_intensity(
            data["stack"].with_thickness(thickness),
            data["wl"],
            data["angles"],
            polarization=polarization,
            refine_points=refine_points,
        )
        stacked = jnp.stack([p.peak for p in peaks]) if polarization == "both" else peaks.peak
        keep = jnp.broadcast_to(data["mask"], stacked.shape)
        return smooth_max(stacked.reshape(-1), temperature=temperature, where=keep.reshape(-1))

    return fn, data


def absolute_field(relative_intensity, irradiance, n0=1.0) -> Array:
    """``|E|`` in V/m from the relative ``|E|^2`` and the incident irradiance in W/m^2 in a medium of index ``n0``."""
    eps0 = 8.8541878128e-12
    return jnp.sqrt(relative_intensity * 2 * irradiance / (n0 * units.C_LIGHT * eps0))
