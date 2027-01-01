"""Seeded stacks and Byrnes helpers shared by the core tests."""

import numpy as np
import tmm

WL = 550e-9


def random_stack(rng, n_layers, lossy=True, exit_real=True):
    """``(nk (N+2,), d (N,))`` with a lossless incidence medium."""
    n = rng.uniform(1.3, 3.5, n_layers + 2)
    k = rng.uniform(0, 0.3, n_layers + 2) * lossy
    n[0], k[0] = rng.uniform(1.0, 1.6), 0.0
    if exit_real:
        k[-1] = 0.0
    n[-1] = max(n[-1], 1.7)
    return n + 1j * k, rng.uniform(20e-9, 300e-9, n_layers)


def qw_mirror(pairs, wl=WL, nh=2.35, nl=1.46, exit_n=1.52):
    nk = np.array([1.0] + [nh, nl] * pairs + [exit_n], complex)
    d = np.array([wl / 4 / nh, wl / 4 / nl] * pairs)
    return nk, d


def byrnes(nk, d, xi, wl, pol):
    """Byrnes ``coh_tmm`` for a real ``xi`` and a lossless incidence medium."""
    th0 = np.arcsin(complex(xi / nk[0]))
    return tmm.coh_tmm(pol, list(nk), [np.inf, *d, np.inf], th0.real if th0.imag == 0 else th0, wl)


def byrnes_back(nk, d, xi, wl, pol):
    th0 = np.arcsin(complex(xi / nk[0]))
    return tmm.coh_tmm_reverse(pol, list(nk), [np.inf, *d, np.inf], th0, wl)
