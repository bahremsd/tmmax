"""Adapter to pyElli (https://github.com/PyEllipsometry/pyElli): read its structures, or use tmmax as one of its solvers.

pyElli works with nanometres and degrees and has the same time factor, the same sign of ``k`` and the same ``r_p`` sign as tmmax.
pyElli is not needed to import this module (``pip install pyElli``).
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ..api import Stack, make_stack, spectrum
from ..materials import from_arrays

__all__ = ["solver", "stack_from_pyelli"]


def _isotropic_index(eps, what):
    eps = np.asarray(eps)
    diagonal = eps[..., 0, 0]
    rest = eps - diagonal[..., None, None] * np.eye(3)
    if np.abs(rest).max() > 1e-12 * np.abs(diagonal).max():
        raise ValueError(f"{what} is anisotropic; this adapter handles isotropic layers (pyElli's Solver4x4 handles tensors)")
    n = np.sqrt(diagonal.astype(complex))
    return np.where(n.imag < 0, -n, n)


def stack_from_pyelli(structure, wavelengths_nm) -> Stack:
    """The stack of an ``elli.Structure`` with its dispersion tabulated on ``wavelengths_nm``; graded layers arrive as their slices."""
    wl = np.atleast_1d(np.asarray(wavelengths_nm, float))
    profile = structure.get_permittivity_profile(wl)
    order = np.argsort(wl)
    if len(wl) == 1:  # a table needs two points
        order, wl = np.array([0, 0]), np.array([wl[0], wl[0] * (1 + 1e-6)])
    layers = []
    for i, (_, eps) in enumerate(profile):
        n = np.broadcast_to(_isotropic_index(eps, f"medium {i}"), (len(profile[0][1]),))[order]
        layers.append(from_arrays(wl if len(set(order)) == 1 else wl[order], n.real, n.imag, unit="nm", name=f"pyElli medium {i}"))
    return make_stack(layers, [d * 1e-9 for d, _ in profile[1:-1]])


@lru_cache(maxsize=1)
def solver():
    """A pyElli solver class: ``structure.evaluate(wavelengths, angle, solver=solver())``."""
    from elli.result import Result
    from elli.solver import Solver

    class SolverTmmax(Solver):
        """2x2 solver for isotropic layers with the kernel of tmmax."""

        def calculate(self):
            wl = np.atleast_1d(np.asarray(self.lbda, float))
            if not jax.config.jax_enable_x64:
                raise RuntimeError("pyElli works in double precision; call jax.config.update('jax_enable_x64', True) first")
            stack = stack_from_pyelli(self.structure, wl)
            pair = spectrum(stack, jnp.asarray(wl * 1e-9), jnp.asarray([np.deg2rad(self.theta_i)]), polarization="both")
            jones = []
            for name in ("r", "t"):
                out = np.zeros((len(wl), 2, 2), complex)
                out[:, 0, 0], out[:, 1, 1] = np.asarray(getattr(pair.p, name))[0], np.asarray(getattr(pair.s, name))[0]
                jones.append(out)
            t = jones[1][:, 1, 1]
            return Result(self.experiment, *jones, np.asarray(pair.s.T)[0] / np.maximum(np.abs(t) ** 2, 1e-300))

    return SolverTmmax
