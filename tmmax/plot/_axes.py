"""Axes, units and colours shared by the plot modules."""

from __future__ import annotations

import numpy as np

__all__ = ["ROLE_COLORS", "SERIES", "UNITS", "get_axes", "host", "layer_colors", "row"]

UNITS = {"nm": (1e9, "nm"), "um": (1e6, "µm"), "m": (1.0, "m")}
#: Okabe-Ito colours: they stay apart for colour-blind readers.
SERIES = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
ROLE_COLORS = {"reflection": "#BDBDBD", "transmission": "#E6F0F8", "missing": "#FFFFFF"}


def get_axes(ax=None, figsize=(7, 4.2)):
    """``(fig, ax)``: the given axes, or a new figure."""
    if ax is not None:
        return ax.figure, ax
    import matplotlib.pyplot as plt

    return plt.subplots(figsize=figsize)


def host(x, dtype=float) -> np.ndarray:
    """NumPy copy of an array; a traced value gives a readable error."""
    import jax

    if isinstance(x, jax.core.Tracer):
        raise TypeError("plots need concrete arrays; call the plot function outside jit, grad and vmap")
    return np.asarray(x, dtype)


def row(x, angle_index: int, what="angle_index") -> np.ndarray:
    """One angle of an ``(n_angles, ...)`` array."""
    x = host(x)
    if not -x.shape[0] <= angle_index < x.shape[0]:
        raise IndexError(f"{what}={angle_index} does not exist; the result has {x.shape[0]} angles")
    return x[angle_index]


def layer_colors(n_layers: int, active_layers=()) -> list:
    """Active layers in strong colours, all other layers in light ones."""
    import matplotlib

    strong, light = matplotlib.colormaps["Dark2"], matplotlib.colormaps["Pastel2"]
    active = {int(i) % n_layers for i in active_layers}
    if not active:
        return [strong(i % 8) for i in range(n_layers)]
    return [(strong if i in active else light)(i % 8) for i in range(n_layers)]
