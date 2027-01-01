"""Effective-medium formulas on permittivities (pure): grains much smaller than the wavelength look like one material."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array, lax

__all__ = ["eps_bruggeman", "eps_bruggeman2", "eps_linear", "eps_looyenga", "eps_lorentz_lorentz", "eps_maxwell_garnett"]


def _weights(eps, f):
    f = jnp.asarray(f)
    f = f / jnp.sum(f, axis=0)
    return f.reshape(f.shape + (1,) * (jnp.ndim(eps) - f.ndim))


def eps_linear(eps, f) -> Array:
    """``sum f_j eps_j`` for ``eps (n_components, ...)``."""
    return jnp.sum(_weights(eps, f) * eps, 0)


def eps_lorentz_lorentz(eps, f) -> Array:
    """Mixing of polarizabilities: ``(eps-1)/(eps+2) = sum f_j (eps_j-1)/(eps_j+2)``."""
    p = jnp.sum(_weights(eps, f) * (eps - 1) / (eps + 2), 0)
    return (1 + 2 * p) / (1 - p)


def eps_looyenga(eps, f) -> Array:
    """``eps^(1/3) = sum f_j eps_j^(1/3)``."""
    return jnp.sum(_weights(eps, f) * (jnp.asarray(eps) + 0j) ** (1 / 3), 0) ** 3


def eps_maxwell_garnett(eps_host, eps_incl, f_incl) -> Array:
    """Spheres of volume fraction ``f_incl`` in a host; for small fractions."""
    d, s = eps_incl - eps_host, eps_incl + 2 * eps_host
    return eps_host * (s + 2 * f_incl * d) / (s - f_incl * d)


def eps_bruggeman2(eps_a, eps_b, f_a, *, depolarization=1 / 3) -> Array:
    """Two-phase Bruggeman mixture, symmetric in its phases. ``depolarization`` is 1/3 for spheres."""
    L = depolarization
    u, f_b = 1 - L, 1 - f_a
    eps_a, eps_b = jnp.asarray(eps_a) + 0j, jnp.asarray(eps_b) + 0j
    B = f_a * (u * eps_a - L * eps_b) + f_b * (u * eps_b - L * eps_a)
    disc = B * B + 4 * u * L * eps_a * eps_b
    zero = disc == 0
    root = jnp.where(zero, 0, jnp.sqrt(jnp.where(zero, 1, disc)))
    plus, minus = (B + root) / (2 * u), (B - root) / (2 * u)
    # The physical root absorbs. Without loss (or with gain) it is the one closer to the volume average.
    mean = f_a * eps_a + f_b * eps_b
    tiny = 100 * jnp.finfo(plus.dtype).eps * jnp.maximum(jnp.abs(plus), jnp.abs(minus))
    closer = jnp.abs(plus - mean) <= jnp.abs(minus - mean)
    clear = (jnp.sign(plus.imag) != jnp.sign(minus.imag)) & (jnp.abs(plus.imag) > tiny) & (jnp.abs(minus.imag) > tiny) & (mean.imag >= 0)
    return jnp.where(jnp.where(clear, plus.imag > 0, closer), plus, minus)


def eps_bruggeman(eps, f, *, depolarization=1 / 3, n_iter: int = 40) -> Array:
    """Bruggeman mixture of any number of phases, by Newton's method with an exact gradient. ``eps (n_components, ...)``."""
    L = depolarization
    f = _weights(eps, f)
    eps = jnp.asarray(eps) + 0j

    def newton(x, eps, f):
        d = x + L * (eps - x)
        value, slope = jnp.sum(f * (eps - x) / d, 0), jnp.sum(-f * eps / (d * d), 0)
        return x - value / slope

    fixed_eps, fixed_f = lax.stop_gradient((eps, f))
    # a complex start above the real axis converges to the absorbing root
    start = eps_looyenga(fixed_eps, jnp.sum(fixed_f, axis=tuple(range(1, fixed_f.ndim))) if fixed_f.ndim > 1 else fixed_f)
    size = jnp.max(jnp.abs(fixed_eps), 0)
    passive = jnp.all(fixed_eps.imag >= 0, 0)
    mixed = jnp.any(fixed_eps.real < 0, 0)
    start = jnp.where(passive & mixed, start.real + 1j * jnp.maximum(start.imag, 0.3 * size), start)
    x = lax.fori_loop(0, n_iter, lambda _, x: newton(x, fixed_eps, fixed_f), start)
    x = lax.stop_gradient(x)
    return newton(newton(x, eps, f), eps, f)  # these two steps carry the first and second derivatives
