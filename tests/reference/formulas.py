"""Closed-form thin-film formulas in float64 NumPy.

This module is deliberately dependency-free: it imports neither ``jax`` nor
``tmmax``. Every function takes refractive indices and angles in the project
conventions (``N = n + i k`` with ``k > 0`` for loss, angles in radians) and
works on scalar or broadcast NumPy arrays.

The formulas are validated against the independent Byrnes ``tmm`` 0.2.0 package
in ``test_formulas.py`` at ``1e-12`` in float64. They are never used to produce
an expected value from tmmax output.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

_TWO_PI = 2.0 * np.pi


class FresnelRT(NamedTuple):
    """Fresnel amplitude coefficients for both polarizations."""

    r_s: np.ndarray
    t_s: np.ndarray
    r_p: np.ndarray
    t_p: np.ndarray


def _as_complex(*values):
    return tuple(np.asarray(value, dtype=np.complex128) for value in values)


def cos_theta(n_from, theta_from, n_to):
    """Return ``cos(theta_to)`` from Snell's law with the physical branch.

    The branch is chosen so that ``Im(n_to * cos(theta_to)) >= 0`` (decaying
    forward wave); when that imaginary part is zero, ``Re(n_to * cos) > 0``.
    Angles may be complex.
    """
    n_from, theta_from, n_to = _as_complex(n_from, theta_from, n_to)
    sine = n_from * np.sin(theta_from) / n_to
    cosine = np.sqrt(1.0 - sine * sine)
    normal = n_to * cosine
    flip = (normal.imag < 0.0) | ((normal.imag == 0.0) & (normal.real < 0.0))
    return np.where(flip, -cosine, cosine)


def fresnel_rt(n_i, n_f, theta_i, theta_f):
    """Fresnel amplitude coefficients at one interface (Byrnes sign)."""
    n_i, theta_i, n_f, theta_f = _as_complex(n_i, theta_i, n_f, theta_f)
    ci = np.cos(theta_i)
    cf = np.cos(theta_f)
    a = n_i * ci
    b = n_f * cf
    r_s = (a - b) / (a + b)
    r_p = (n_f * ci - n_i * cf) / (n_f * ci + n_i * cf)
    t_s = 2.0 * a / (a + b)
    t_p = 2.0 * n_i * ci / (n_f * ci + n_i * cf)
    return FresnelRT(r_s, t_s, r_p, t_p)


def power_from_t(pol, t, n_i, n_f, theta_i, theta_f):
    """Transmitted power from an amplitude ``t`` (Byrnes ``T_from_t``)."""
    n_i, theta_i, n_f, theta_f = _as_complex(n_i, theta_i, n_f, theta_f)
    t = np.asarray(t, dtype=np.complex128)
    if pol == "s":
        ratio = (n_f * np.cos(theta_f)).real / (n_i * np.cos(theta_i)).real
    elif pol == "p":
        ratio = (n_f * np.conj(np.cos(theta_f))).real / (n_i * np.conj(np.cos(theta_i))).real
    else:
        raise ValueError(f"unknown polarization {pol!r}")
    return np.abs(t) ** 2 * ratio


def _rt_from_angles(pol, n_i, n_f, theta_i, theta_f):
    coef = fresnel_rt(n_i, n_f, theta_i, theta_f)
    if pol == "s":
        r, t = coef.r_s, coef.t_s
    elif pol == "p":
        r, t = coef.r_p, coef.t_p
    else:
        raise ValueError(f"unknown polarization {pol!r}")
    return np.abs(r) ** 2, power_from_t(pol, t, n_i, n_f, theta_i, theta_f)


def airy_film_RT(n_0, n_1, n_s, thickness, wavelength, theta_0, pol):
    """R, T of one film between two semi-infinite media (Airy formula).

    ``thickness`` and ``wavelength`` share a unit (metres in the tests).
    Scalars and broadcast arrays are accepted.
    """
    n_0, n_1, n_s = _as_complex(n_0, n_1, n_s)
    thickness = np.asarray(thickness, dtype=np.float64)
    wavelength = np.asarray(wavelength, dtype=np.float64)
    theta_0 = np.asarray(theta_0, dtype=np.float64)
    thickness, wavelength, theta_0 = np.broadcast_arrays(thickness, wavelength, theta_0)

    cos_0 = cos_theta(n_0, theta_0, n_0)
    cos_1 = cos_theta(n_0, theta_0, n_1)
    cos_s = cos_theta(n_0, theta_0, n_s)
    theta_1 = np.arccos(cos_1)
    theta_s = np.arccos(cos_s)

    delta = _TWO_PI * n_1 * thickness * cos_1 / wavelength
    phase = np.exp(1j * delta)
    coef_01 = fresnel_rt(n_0, n_1, theta_0, theta_1)
    coef_1s = fresnel_rt(n_1, n_s, theta_1, theta_s)
    if pol == "s":
        r_01, t_01, r_1s, t_1s = coef_01.r_s, coef_01.t_s, coef_1s.r_s, coef_1s.t_s
    elif pol == "p":
        r_01, t_01, r_1s, t_1s = coef_01.r_p, coef_01.t_p, coef_1s.r_p, coef_1s.t_p
    else:
        raise ValueError(f"unknown polarization {pol!r}")

    denominator = 1.0 + r_01 * r_1s * phase * phase
    r = (r_01 + r_1s * phase * phase) / denominator
    t = (t_01 * t_1s * phase) / denominator
    R = np.abs(r) ** 2
    T = power_from_t(pol, t, n_0, n_s, theta_0, theta_s)
    return R, T


def qw_mirror_RT(n_0, n_H, n_L, n_s, num_pairs):
    """R, T of the lossless quarter-wave mirror ``n_0 | (HL)^N H | n_s``.

    Uses the admittance ``Y = (n_H / n_L)**(2N) * n_H**2 / n_s`` (Macleod).
    """
    n_0 = complex(n_0)
    n_H = complex(n_H)
    n_L = complex(n_L)
    n_s = complex(n_s)
    admittance = (n_H / n_L) ** (2 * int(num_pairs)) * n_H**2 / n_s
    r = (n_0 - admittance) / (n_0 + admittance)
    R = np.abs(r) ** 2
    T = 4.0 * n_0.real * admittance.real / np.abs(n_0 + admittance) ** 2
    return R, T


def fabry_perot_T(n_0, n_1, thickness, wavelength, theta_0=0.0):
    """Transmitted power of a lossless symmetric slab (Fabry-Perot)."""
    n_0 = complex(n_0)
    n_1 = complex(n_1)
    R_1 = _rt_from_angles("s", n_0, n_1, theta_0, np.arccos(cos_theta(n_0, theta_0, n_1)))[0]
    finesse = 4.0 * R_1 / (1.0 - R_1) ** 2
    cos_1 = cos_theta(n_0, theta_0, n_1)
    delta = _TWO_PI * n_1 * np.asarray(thickness) * cos_1 / np.asarray(wavelength)
    return 1.0 / (1.0 + finesse * np.sin(delta) ** 2)


def incoherent_slab_RT(n_0, n_1, thickness, wavelength, pol, theta_0=0.0):
    """R, T of one incoherent slab (Katsidis & Siapkas form).

    The two interfaces are kept distinct (a lossy exit side has
    ``T_reverse != T_forward``), and ``tau = exp(-4 pi Im(n cos theta) d / lam)``
    is the single-pass intensity attenuation. This reproduces Byrnes ``inc_tmm``
    exactly for a three-layer ``i / i / i`` stack.
    """
    n_0, n_1 = _as_complex(n_0, n_1)
    cos_1 = cos_theta(n_0, theta_0, n_1)
    theta_1 = np.arccos(cos_1)
    R_01 = _rt_from_angles(pol, n_0, n_1, theta_0, theta_1)[0]
    T_01 = _rt_from_angles(pol, n_0, n_1, theta_0, theta_1)[1]
    R_10 = _rt_from_angles(pol, n_1, n_0, theta_1, theta_0)[0]
    T_10 = _rt_from_angles(pol, n_1, n_0, theta_1, theta_0)[1]
    thickness = np.asarray(thickness, dtype=np.float64)
    wavelength = np.asarray(wavelength, dtype=np.float64)
    tau = np.exp(-4.0 * np.pi * (n_1 * cos_1).imag * thickness / wavelength)

    first = np.array([[1.0, -R_10], [R_01, T_10 * T_01 - R_10 * R_01]]) / T_01
    second = np.array([[1.0, -R_01], [R_10, T_01 * T_10 - R_01 * R_10]]) / T_10
    middle = np.array([[1.0 / tau, 0.0], [0.0, tau]])
    matrix = first @ (middle @ second)
    T = 1.0 / matrix[0, 0]
    R = matrix[1, 0] / matrix[0, 0]
    return R, T


def phase_averaged_T(n_0, n_1, n_s, thickness, wavelength, pol, theta_0=0.0, nodes=64):
    """Coherent T averaged over one period ``pi`` of the film phase ``delta``.

    A lossless slab's transmittance is periodic in ``delta`` with period ``pi``;
    the average is taken with ``nodes`` Gauss-Legendre points placed uniformly
    in ``delta`` over one period, mapping each node back to a thickness.
    """
    n_0, n_1, n_s = _as_complex(n_0, n_1, n_s)
    cos_1 = cos_theta(n_0, theta_0, n_1)
    delta_0 = _TWO_PI * n_1 * thickness * cos_1 / wavelength
    nodes_x, weights = np.polynomial.legendre.leggauss(nodes)
    deltas = delta_0 + (nodes_x + 1.0) * np.pi / 2.0
    thicknesses = np.real(deltas * wavelength / (_TWO_PI * n_1 * cos_1))
    _, T = airy_film_RT(n_0, n_1, n_s, thicknesses, wavelength, theta_0, pol)
    return np.sum(weights * T) / np.sum(weights)
