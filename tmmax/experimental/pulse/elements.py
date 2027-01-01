"""Phase of grating and prism pairs, in the same form as that of a mirror (``PhaseDerivatives``)."""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp

from ...ultrafast import PhaseDerivatives, omega_to_wavelength, phase_derivatives

__all__ = ["grating_pair", "prism_pair"]

C_M_PER_FS = 299792458.0 * 1e-15


def grating_pair(omega, *, groove_density, separation, angle, diffraction_order: int = -1, order: int = 3) -> PhaseDerivatives:
    """One pass through two parallel gratings (E. B. Treacy, IEEE J. Quantum Electron. 5, 454 (1969)).

    ``groove_density`` in 1/m, ``separation`` along the normal in metres, ``angle`` of incidence in radians. Between the gratings the light has the in-plane
    wavevector ``k sin(angle) + m 2 pi G``, so the phase is ``separation * sqrt(k^2 - kx^2)``. A real compressor uses two passes. The GDD is negative.
    Where the diffracted wave does not travel the phase is set to 0.
    """

    def amplitude(w):
        k = w / C_M_PER_FS
        kx = k * jnp.sin(angle) + diffraction_order * 2 * jnp.pi * groove_density
        kz2 = k * k - kx * kx
        return jnp.exp(1j * separation * jnp.where(kz2 > 0, jnp.sqrt(jnp.where(kz2 > 0, kz2, 1.0)), 0.0))

    return phase_derivatives(amplitude, jnp.asarray(omega), order=order)


def prism_pair(omega, index: Callable, *, apex_separation, insertion=0.0, reference_wavelength, apex_angle=None, order: int = 3) -> PhaseDerivatives:
    """One pass through two prisms, tip to tip (R. L. Fork, O. E. Martinez, J. P. Gordon, Opt. Lett. 9, 150 (1984)).

    ``index(wavelength)`` is the real index; ``insertion`` the glass path in metres. The apex angle defaults to Brewster's angle at minimum deviation for
    ``reference_wavelength``, whose ray runs along the line between the tips. Air path: ``apex_separation * cos(beta)`` with the deviation ``beta``.
    """
    wl0 = jnp.asarray(reference_wavelength, jnp.result_type(float))
    n0 = index(wl0)
    apex = 2 * jnp.arctan(1 / n0) if apex_angle is None else apex_angle
    entrance = jnp.arcsin(n0 * jnp.sin(apex / 2))
    leave = lambda n: jnp.arcsin(n * jnp.sin(apex - jnp.arcsin(jnp.sin(entrance) / n)))

    def amplitude(w):
        n = index(omega_to_wavelength(w))
        path = apex_separation * jnp.cos(leave(n) - leave(n0)) + insertion * n
        return jnp.exp(1j * w / C_M_PER_FS * path)

    return phase_derivatives(amplitude, jnp.asarray(omega), order=order)
