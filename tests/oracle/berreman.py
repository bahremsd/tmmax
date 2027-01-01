"""Independent 4x4 reference in float64 NumPy and SciPy: plane waves of the full 6x6 Maxwell problem, no JAX and no code of the library."""

import numpy as np
from scipy.linalg import expm


def maxwell_modes(C, xi):
    """The four ``q`` and fields ``(E, H)`` of a medium with the 6x6 matrix ``C``: ``k x E = B``, ``k x H = -D`` with ``k = (xi, 0, q)``.

    Written as a generalized eigenvalue problem ``(A0 + q A1) f = 0`` with two infinite roots.
    """
    from scipy.linalg import eig

    cross = lambda k: np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], complex)
    Z = np.zeros((3, 3))
    block = lambda K: np.block([[Z, K], [K, Z]])  # rows: D = -k x H, B = k x E
    J = np.diag([-1, -1, -1, 1, 1, 1])
    A0, A1 = J @ block(cross([xi, 0, 0])) - C, J @ block(cross([0, 0, 1.0]))
    w, v = eig(A0, -A1)
    keep = np.isfinite(w) & (np.abs(w) < 1e8)
    return w[keep], v[:, keep]


def psi(f):
    return np.array([f[0], f[4], f[1], -f[3]])


def flux(p):
    return (p[0] * p[1].conj() + p[2] * p[3].conj()).real


def isotropic_waves(n, xi):
    q = np.sqrt(n * n - xi * xi + 0j)
    q = -q if (q.imag < -1e-12 or (abs(q.imag) < 1e-12 and q.real < 0)) else q
    return np.array([[0, q / n, 0, -q / n], [0, n, 0, n], [1, 0, 1, 0], [q, 0, -q, 0]], complex)


def crystal_waves(eps, xi):
    """Forward waves of an anisotropic exit medium, unsorted, normalized to unit power flow."""
    q, f = maxwell_modes(np.block([[eps, np.zeros((3, 3))], [np.zeros((3, 3)), np.eye(3)]]), xi)
    P = np.array([psi(f[:, i]) for i in range(4)]).T
    S = np.array([flux(P[:, i]) for i in range(4)])
    forward = np.where(np.abs(q.imag) > 1e-9, q.imag > 0, S > 0)
    assert forward.sum() == 2
    return P[:, forward], q[forward]


def layer(C, xi, d, k0):
    """Transfer matrix ``Psi(0) = M Psi(d)`` from the six Maxwell equations, eliminating ``E_z`` and ``H_z`` numerically."""
    q, f = maxwell_modes(C, xi)
    P = np.array([psi(f[:, i]) for i in range(4)]).T
    if np.linalg.cond(P) < 1e7:
        return P @ np.diag(np.exp(-1j * k0 * d * q)) @ np.linalg.inv(P)
    # equal modes: nudge the tensor by an amount far below the tolerance of the tests
    rng = np.random.default_rng(0)
    bump = rng.normal(size=(6, 6)) * 1e-9
    return layer(C + bump + bump.T, xi, d, k0)


def solve(eps_layers, d, n_in, exit_eps, wl, xi, me=None):
    """``r, t`` in (s, p), ``[out, in]``. ``exit_eps`` is an index (isotropic) or a tensor; then ``t`` is not returned but the power per input."""
    k0 = 2 * np.pi / wl
    M = np.eye(4, dtype=complex)
    for j, e in enumerate(eps_layers):
        mu, a, b = (np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))) if me is None else (m[j] for m in me)
        M = M @ layer(np.block([[e, a], [b, mu]]), xi, d[j], k0)
    top = isotropic_waves(n_in, xi)
    bottom = isotropic_waves(exit_eps, xi)[:, :2] if np.ndim(exit_eps) == 0 else crystal_waves(exit_eps, xi)[0]
    G = np.linalg.solve(top, M @ bottom)
    t = np.linalg.inv(G[:2])
    power = np.array([flux(bottom @ t[:, i]) for i in range(2)]) / flux(top[:, 0])
    return G[2:] @ t, t, power


__all__ = ["crystal_waves", "expm", "flux", "isotropic_waves", "layer", "maxwell_modes", "solve"]
