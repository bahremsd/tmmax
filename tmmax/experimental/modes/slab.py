"""Analytic modes of one layer between two half-spaces (host side, no solver call): the reference for the general solver."""

from __future__ import annotations

import numpy as np

__all__ = ["slab_modes"]


def slab_modes(n_substrate: float, n_core: float, n_cover: float, thickness: float, wavelength: float, *, polarization: str = "s") -> np.ndarray:
    """Effective indices of all bound modes, highest first; lossless media, ``n_core`` the largest index."""
    k0, low = 2 * np.pi / wavelength, max(n_substrate, n_cover)
    if n_core <= low:
        return np.zeros(0)
    factor = (1.0, 1.0) if polarization == "s" else ((n_core / n_cover) ** 2, (n_core / n_substrate) ** 2)

    def phase(n):  # falls steadily from the light line to the core index
        kappa = np.sqrt(np.maximum(n_core**2 - n * n, 0))
        tail = sum(np.arctan2(f * np.sqrt(np.maximum(n * n - x * x, 0)), kappa) for f, x in zip(factor, (n_cover, n_substrate)))
        return k0 * thickness * kappa - tail

    modes = []
    for m in range(int(phase(low) / np.pi) + 1 if phase(low) >= 0 else 0):
        a, b = low, n_core
        for _ in range(200):
            c = (a + b) / 2
            a, b = (c, b) if phase(c) > m * np.pi else (a, c)
        modes.append((a + b) / 2)
    return np.array(modes)
