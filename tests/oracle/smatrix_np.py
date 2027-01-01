"""Float64 NumPy transfer-matrix oracle for multilayer R/T (TEST-05).

This module is a test-only, independent second implementation. It imports only
NumPy, never JAX or tmmax, and always works in float64 / complex128 so it can
judge the JAX kernels. It is not shipped (D9).

Conventions follow the guide: ``N = n + i k`` with ``k > 0`` for loss, angles in
radians, thicknesses and wavelengths in metres, time factor ``exp(-i w t)`` and
the Byrnes sign convention (``r_p = -r_s`` at normal incidence). The coherent
solver is the stable substrate-to-top (Airy/Redheffer) recursion.
"""

from __future__ import annotations

import numpy as np

_TWO_PI = 2.0 * np.pi


def _as_nk(nk):
    nk = np.asarray(nk, dtype=np.complex128)
    if nk.ndim != 2:
        raise ValueError(f"nk must be 2-D (N+2, n_wl), got shape {nk.shape}")
    return nk


def _q(eps, xi):
    """Normal wavevector ``q_j = sqrt(eps_j - xi^2)`` with ``Im(q) >= 0``.

    ``eps`` is ``(N + 2, n_wl)`` complex, ``xi`` is ``(n_ang, n_wl)`` complex.
    The branch keeps the physically forward, decaying wave: principal square
    root, sign flipped wherever ``Im(q) < 0``.
    """
    q = np.sqrt(eps[None, :, :] - xi[:, None, :] ** 2)
    return np.where(q.imag < 0.0, -q, q)


def _fresnel(nk, q, pol):
    """Fresnel amplitudes for every interface ``j -> j+1``.

    ``nk`` is ``(N + 2, n_wl)``, ``q`` is ``(n_ang, N + 2, n_wl)``. Returns
    ``r, t`` shaped ``(n_ang, N + 1, n_wl)``. Uses ``cos = q / n`` and the
    Byrnes interface equations; ``r_p`` equals ``(eps_f q_i - eps_i q_f) /
    (eps_f q_i + eps_i q_f)``.
    """
    n_i = nk[None, :-1, :]
    n_f = nk[None, 1:, :]
    q_i = q[:, :-1, :]
    q_f = q[:, 1:, :]
    cos_i = q_i / n_i
    cos_f = q_f / n_f
    if pol == "s":
        den = q_i + q_f
        return (q_i - q_f) / den, 2.0 * q_i / den
    if pol == "p":
        den = n_f * cos_i + n_i * cos_f
        return (n_f * cos_i - n_i * cos_f) / den, 2.0 * q_i / den
    raise ValueError(f"unknown polarization {pol!r}")


def _power_ratio(nk_i, q_i, nk_f, q_f, pol):
    """Power-flow factor ``T / |t|^2`` (Byrnes ``T_from_t``)."""
    n_i = nk_i[None, :]
    n_f = nk_f[None, :]
    cos_i = q_i / n_i
    cos_f = q_f / n_f
    if pol == "s":
        num = (n_f * cos_f).real
        den = (n_i * cos_i).real
    elif pol == "p":
        num = (n_f * np.conj(cos_f)).real
        den = (n_i * np.conj(cos_i)).real
    else:
        raise ValueError(f"unknown polarization {pol!r}")
    return num / den


def _coherent_group(nk, d, wl, xi, pol):
    """R, T of one coherent group between its two boundary media.

    ``nk`` is ``(M + 2, n_wl)``, ``d`` is ``(M,)``, ``wl`` is ``(n_wl,)``,
    ``xi`` is ``(n_ang, n_wl)``. Returns ``R, T`` shaped ``(n_ang, n_wl)``.
    """
    nk = _as_nk(nk)
    d = np.asarray(d, dtype=np.float64)
    eps = nk**2
    q = _q(eps, xi)
    r, t = _fresnel(nk, q, pol)
    r_tot = r[:, -1, :]
    t_tot = t[:, -1, :]
    if d.size:
        phase = q[:, 1:-1, :] * (_TWO_PI * d[None, :, None] / wl[None, None, :])
        for j in range(d.size - 1, -1, -1):
            e = np.exp(1j * phase[:, j, :])
            e2 = e * e
            den = 1.0 + r[:, j, :] * r_tot * e2
            r_tot = (r[:, j, :] + r_tot * e2) / den
            t_tot = t[:, j, :] * t_tot * e / den
    R = np.abs(r_tot) ** 2
    T = np.abs(t_tot) ** 2 * _power_ratio(nk[0], q[:, 0, :], nk[-1], q[:, -1, :], pol)
    return np.asarray(R, dtype=np.float64), np.asarray(T, dtype=np.float64)


def _incident_xi(nk, theta):
    n0 = np.asarray(nk[0], dtype=np.complex128)
    theta = np.asarray(theta, dtype=np.float64)
    return n0[None, :] * np.sin(theta)[:, None]


def rt_coherent(nk, d, wl, theta, pol):
    """Coherent R, T; helper exposed for the tests."""
    nk = _as_nk(nk)
    d = np.asarray(d, dtype=np.float64)
    wl = np.asarray(wl, dtype=np.float64)
    xi = _incident_xi(nk, theta)
    return _coherent_group(nk, d, wl, xi, pol)


def _inc_indices(incoherent, n_layers):
    """Medium indices that are incoherent: 0, N+1 and every flagged layer."""
    inc = [0]
    for j in range(n_layers):
        if bool(incoherent[j]):
            inc.append(j + 1)
    inc.append(n_layers + 1)
    return inc


def rt_incoherent(nk, d, wl, theta, pol, incoherent):
    """Partly coherent stack: coherent groups joined by intensity matrices.

    Implements the same recursion as the guide's section 3 and Byrnes'
    ``inc_tmm``: each pair of neighbouring incoherent media is bridged by the
    forward and backward R/T of the coherent group (or the bare interface) in
    between; internal incoherent layers contribute the pass factor
    ``P = exp(-2 Im(phi))`` (floored at 1e-30 to keep the matrix finite).
    """
    nk = _as_nk(nk)
    d = np.asarray(d, dtype=np.float64)
    wl = np.asarray(wl, dtype=np.float64)
    n_layers = d.size
    if nk.shape[0] != n_layers + 2:
        raise ValueError("nk must have n_layers + 2 rows")
    incoherent = np.asarray(incoherent, dtype=bool)
    if incoherent.shape != (n_layers,):
        raise ValueError("incoherent must have one flag per finite layer")
    xi = _incident_xi(nk, theta)
    n_ang = xi.shape[0]
    n_wl = nk.shape[1]
    inc = _inc_indices(incoherent, n_layers)
    n_inc = len(inc)

    # Forward/backward R, T for the coherent group (or bare interface) between
    # each pair of consecutive incoherent media.
    Rf = np.zeros((n_inc - 1, n_ang, n_wl))
    Tf = np.zeros_like(Rf)
    Rb = np.zeros_like(Rf)
    Tb = np.zeros_like(Rf)
    for k in range(n_inc - 1):
        a, b = inc[k], inc[k + 1]
        sub_nk = nk[a : b + 1]
        sub_d = d[a : b - 1]
        Rf[k], Tf[k] = _coherent_group(sub_nk, sub_d, wl, xi, pol)
        Rb[k], Tb[k] = _coherent_group(sub_nk[::-1], sub_d[::-1], wl, xi, pol)

    # Pass factor of every internal incoherent layer (index 1 .. n_inc - 2).
    q = _q(nk**2, xi)
    P = np.ones((n_inc, n_ang, n_wl))
    for i in range(1, n_inc - 1):
        medium = inc[i]
        phase = q[:, medium, :] * (_TWO_PI * d[medium - 1] / wl[None, :])
        P[i] = np.maximum(np.exp(-2.0 * phase.imag), 1e-30)

    def _star(k):
        """Matrix for pair ``k`` (between inc k and k+1) without propagation."""
        one = np.ones((n_ang, n_wl))
        top = np.stack([one, -Rb[k]], axis=-1)
        bot = np.stack([Rf[k], Tb[k] * Tf[k] - Rb[k] * Rf[k]], axis=-1)
        return np.stack([top, bot], axis=-2) / Tf[k][:, :, None, None]

    def _dot(x, y):
        return np.einsum("...ij,...jk->...ik", x, y)

    ltilde = _star(0)
    for i in range(1, n_inc - 1):
        prog = np.zeros((n_ang, n_wl, 2, 2))
        prog[..., 0, 0] = 1.0 / P[i]
        prog[..., 1, 1] = P[i]
        ltilde = _dot(ltilde, _dot(prog, _star(i)))

    T = 1.0 / ltilde[..., 0, 0]
    R = ltilde[..., 1, 0] / ltilde[..., 0, 0]
    return np.asarray(R.real, dtype=np.float64), np.asarray(T.real, dtype=np.float64)


def rt_oracle(nk, d, wl, theta, pol, incoherent=None):
    """Return ``(R, T)`` each ``(n_ang, n_wl)`` float64.

    ``nk`` is ``(N + 2, n_wl)`` complex (row 0 incidence, row N+1 exit),
    ``d`` is ``(N,)`` metres, ``wl`` is ``(n_wl,)`` metres, ``theta`` is
    ``(n_ang,)`` radians, ``pol`` is ``"s"`` or ``"p"``. ``incoherent`` is an
    optional ``(N,)`` boolean mask (``True`` = incoherent).
    """
    nk = _as_nk(nk)
    d = np.asarray(d, dtype=np.float64)
    wl = np.asarray(wl, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    if d.shape != (nk.shape[0] - 2,):
        raise ValueError("d must have one thickness per finite layer")
    if incoherent is None:
        R, T = rt_coherent(nk, d, wl, theta, pol)
    else:
        R, T = rt_incoherent(nk, d, wl, theta, pol, incoherent)
    return np.asarray(R, dtype=np.float64), np.asarray(T, dtype=np.float64)
