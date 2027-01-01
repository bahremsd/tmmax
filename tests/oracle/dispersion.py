"""Float64 NumPy versions of the dispersion models, written independently of the JAX code (MAT-06)."""

import numpy as np

HC = 6.62607015e-34 * 299792458.0 / 1.602176634e-19


def cauchy(wl, a, b, c, k_amp=0.0, decay=0.0, edge=0.0):
    um = wl * 1e6
    return a + b * um**-2.0 + c * um**-4.0 + 1j * k_amp * np.exp(decay * (HC / wl - edge))


def _root(eps):
    n = np.sqrt(np.asarray(eps, complex))
    return np.where(n.imag < 0, -n, n)


def sellmeier(wl, b, c, offset=0.0):
    um2 = (wl * 1e6) ** 2
    return _root(1 + offset + sum(bi * um2 / (um2 - ci) for bi, ci in zip(b, c)))


def drude_lorentz(wl, eps_inf, ep, gd, amp, e0, g):
    E = HC / wl
    eps = eps_inf - ep**2 / (E**2 + 1j * gd * E)
    for A, E0, G in zip(amp, e0, g):
        eps = eps + A / (E0**2 - E**2 - 1j * G * E)
    return _root(eps)


def tauc_lorentz_eps2(E, eg, a, e0, c):
    E = np.asarray(E, float)
    return np.where(E > eg, a * e0 * c * (E - eg) ** 2 / ((E**2 - e0**2) ** 2 + c**2 * E**2) / E, 0.0)


def kramers_kronig_eps1(eps2, E, eg, eps_inf, top=2e4, m=400001):
    """``eps_inf + 2/pi P int x eps2(x)/(x^2-E^2) dx`` with the pole subtracted analytically."""
    u = np.linspace(np.log(1e-9), np.log(top), m)
    x = eg + np.exp(u)
    e2 = float(eps2(np.array([E]))[0])
    den = x**2 - E**2
    safe = np.where(np.abs(den) < 1e-12, 1.0, den)
    f = np.where(np.abs(den) < 1e-12, 0.0, (x * eps2(x) - E * e2) / safe)
    integral = np.trapezoid(f * np.exp(u), u)
    # P int_eg^inf E e2/(x^2-E^2) dx
    lo = eg + 1e-9
    pole = 0.0 if e2 == 0 else E * e2 / (2 * E) * -np.log(abs((lo - E) / (lo + E)))
    pole -= 0.0 if e2 == 0 else E * e2 / (2 * E) * -np.log(abs((x[-1] - E) / (x[-1] + E)))
    return eps_inf + 2 / np.pi * (integral + pole)
