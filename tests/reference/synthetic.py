"""Constant-refractive-index synthetic ``data`` tables for the legacy kernels.

The legacy material table has shape ``(n_materials, 3, max_dim)`` with rows
``[wavelength_m, n, k]`` (``tmmax/data.py``). A two-point table whose ``n`` and
``k`` are constant is a non-dispersive material, which the analytic tests need
for exact conditions such as ``n_1 = sqrt(n_0 n_s)``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

#: Two well-separated wavelength points; ``jnp.interp`` then returns the
#: constant for any wavelength in between.
WAVELENGTH_POINTS_M = (1e-9, 1e-3)


def constant_table(materials, wavelengths=WAVELENGTH_POINTS_M):
    """Return ``(data, names)`` for a mapping ``name -> complex nk``.

    ``data`` has the legacy layout ``(n_materials, 3, n_wavelengths)`` with rows
    ``[wavelength_m, n, k]``.
    """
    names = list(materials)
    wavelength = np.asarray(wavelengths, dtype=np.float64)
    data = np.zeros((len(names), 3, wavelength.size), dtype=np.float64)
    for index, name in enumerate(names):
        nk = complex(materials[name])
        data[index, 0, :] = wavelength
        data[index, 1, :] = nk.real
        data[index, 2, :] = nk.imag
    return jnp.asarray(data), names


def distribution(names, labels):
    """Map a list of material ``labels`` to indices into ``names``."""
    index = {name: position for position, name in enumerate(names)}
    return jnp.asarray([index[label] for label in labels])
