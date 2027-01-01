"""Refit the constants of ``tmmax/core/_memory_model.py`` from compiled programs.

Run ``JAX_ENABLE_X64=0 python benchmarks/fit_memory_model.py`` and copy the two numbers.
"""

import jax
import jax.numpy as jnp
import numpy as np

from tmmax.core import coherent


def temp_bytes(n_layers, grad, n_wl=128, n_angles=16):
    """Peak temporary bytes per point and medium (complex64, one polarization)."""
    nk = jnp.full((n_wl, n_layers + 2), 1.5 + 0.01j)
    wl, xi = jnp.linspace(4e-7, 8e-7, n_wl), jnp.zeros((n_angles, n_wl))

    def total(d):
        return coherent(nk, d, wl, xi).R.sum()

    fn = jax.grad(total) if grad else (lambda d: coherent(nk, d, wl, xi).R)
    stats = jax.jit(fn).lower(jnp.full(n_layers, 1e-7)).compile().memory_analysis()
    return stats.temp_size_in_bytes / (n_wl * n_angles * (n_layers + 2))


if __name__ == "__main__":
    layers = (5, 20, 50, 100)
    forward = np.mean([temp_bytes(n, False) for n in layers])
    backward = np.mean([temp_bytes(n, True) for n in layers])
    print(f"FORWARD_BYTES = {forward:.0f}\nGRAD_BYTES = {backward - forward:.0f}")
