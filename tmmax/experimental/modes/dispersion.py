"""Modes over the wavelength: maps and followed branches."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array, lax

from ...api import Stack, spectrum
from .solver import refine_mode

__all__ = ["dispersion_map", "follow_modes"]


def dispersion_map(stack: Stack, wavelengths, xi, *, polarization: str = "p", quantity: str = "log_abs_inv_r") -> Array:
    """``(n_xi, n_wl)`` map whose dark lines (``"log_abs_inv_r"``) or bright lines (``"im_r"``, ``"absorptance"``) are modes.

    Put a prism first for ``"absorptance"``. A lossless mode is a line without width: use :func:`follow_modes` for it.
    """
    out = spectrum(stack, wavelengths, xi=xi, polarization=polarization)
    if quantity == "log_abs_inv_r":
        return -jnp.log10(jnp.maximum(jnp.abs(out.r), jnp.finfo(out.R.dtype).tiny))
    if quantity == "im_r":
        return jnp.imag(out.r)
    if quantity == "absorptance":
        return out.A
    raise ValueError(f"quantity must be 'log_abs_inv_r', 'im_r' or 'absorptance', got {quantity!r}")


@partial(jax.jit, static_argnames=("polarization", "sheet", "n_newton"))
def follow_modes(stack: Stack, wavelengths, xi0, *, polarization: str = "s", sheet=(1, 1), n_newton: int = 12) -> tuple[Array, Array]:
    """Follow modes from the first wavelength: ``(neff, alive)`` of shape ``(n_modes, n_wl)``.

    ``xi0 (n_modes,)`` are the modes at ``wavelengths[0]``. Every solution starts the search at the next wavelength, extrapolated along its slope, so
    take small steps. A branch ends where it jumps or where its field stops decaying.
    """
    from ...materials import resolve_nk

    wl = jnp.asarray(wavelengths, jnp.result_type(float))
    index = jnp.real(resolve_nk(stack.materials, stack.layout, wl))
    light_line = jnp.maximum(index[:, 0], index[:, -1])
    limit = 0.02 * jnp.max(index)

    def branch(x0):
        def step(carry, inputs):
            guess, slope, last_wl, alive = carry
            w, line = inputs
            start = guess + slope * (w - last_wl)
            x = refine_mode(start, stack, w, polarization=polarization, sheet=sheet, n_newton=n_newton)
            ok = alive & jnp.isfinite(x) & (jnp.abs(x - start) < limit) & ((x.real > line) | (sheet != (1, 1)))
            dw = w - last_wl
            new_slope = jnp.where(dw != 0, (x - guess) / jnp.where(dw != 0, dw, 1), 0)
            return (jnp.where(ok, x, guess), jnp.where(ok, new_slope, slope), w, ok), (jnp.where(ok, x, jnp.nan), ok)

        x0 = jnp.asarray(x0).astype(jnp.result_type(float, 1j))
        return lax.scan(step, (x0, jnp.zeros_like(x0), wl[0], jnp.asarray(True)), (wl, light_line))[1]

    return jax.vmap(branch)(jnp.atleast_1d(jnp.asarray(xi0)))
