"""Spectra as lines and as wavelength-angle maps."""

from __future__ import annotations

import numpy as np

from ._axes import SERIES, UNITS, get_axes, host, row

__all__ = ["plot_spectrum", "plot_spectrum_map"]


def plot_spectrum(wavelengths, result, *, quantities=("R", "T"), angle_index: int = 0, ax=None, wavelength_unit="nm", labels=None):
    """Lines of ``result.R``, ``.T``, ``.A`` (``(n_angles, n_wl)``) or of the entries of a dict, for one angle."""
    scale, unit = UNITS[wavelength_unit]
    x = host(wavelengths) * scale
    fig, ax = get_axes(ax)
    for i, name in enumerate(quantities):
        values = result[name] if isinstance(result, dict) else getattr(result, name)
        ax.plot(x, row(values, angle_index), color=SERIES[i % len(SERIES)], label=name if labels is None else labels[i])
    ax.set(xlabel=f"Wavelength ({unit})", ylabel="Fraction of the incident power", xlim=(x.min(), x.max()))
    ax.legend(frameon=False)
    return fig, ax


def plot_spectrum_map(wavelengths, angles, values, *, ax=None, cmap="viridis", vmin=0.0, vmax=1.0, wavelength_unit="nm", label="R"):
    """``values (n_angles, n_wl)`` as an image; ``angles`` in radians, shown in degrees."""
    scale, unit = UNITS[wavelength_unit]
    fig, ax = get_axes(ax)
    image = ax.pcolormesh(host(wavelengths) * scale, np.rad2deg(host(angles)), host(values), cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
    ax.set(xlabel=f"Wavelength ({unit})", ylabel="Angle of incidence (deg)")
    fig.colorbar(image, ax=ax, label=label)
    return fig, ax
