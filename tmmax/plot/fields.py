"""Fields, absorption and generation along the depth of a stack."""

from __future__ import annotations

import numpy as np

from ._axes import SERIES, UNITS, get_axes, host

__all__ = ["plot_absorption_map", "plot_field_profile", "plot_generation"]

_LABELS = {"intensity": "|E|² / |E₀|²", "absorption": "Absorbed power density (1/m)", "poynting_z": "Net power flux"}


def _bands(ax, x, index, labels, first):
    """Shade the layers and write their names on top; ``first`` is the layer number of the first name."""
    ends = np.flatnonzero(np.diff(index)) + 1
    for start, stop in zip([0, *ends], [*ends, len(index)]):
        i = int(index[start])
        low, high = x[start], x[stop - 1]
        ax.axvspan(low, high, color="0.93" if i % 2 else "1.0", zorder=0, linewidth=0)
        if 0 <= i - first < len(labels):
            ax.text((low + high) / 2, 1.01, labels[i - first], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)


def plot_field_profile(profile, *, layer_labels, quantity="intensity", wavelength_index: int = 0, angle_index: int = 0, unit="nm", ax=None):
    """``|E|^2``, absorption density or power flux of ``tmmax.fields.field_profile`` against the depth."""
    values = getattr(profile, quantity)
    if values is None:
        raise ValueError(f"the profile has no {quantity!r}; ask field_profile for it with outputs=")
    scale, text = UNITS[unit]
    x = host(profile.z) * scale
    fig, ax = get_axes(ax)
    _bands(ax, x, host(profile.layer_index, int), layer_labels, 1)
    ax.plot(x, host(values)[angle_index, wavelength_index], color=SERIES[0])
    ax.set(xlabel=f"Depth ({text})", ylabel=_LABELS[quantity], xlim=(x.min(), x.max()))
    return fig, ax


def plot_absorption_map(profile, wavelengths, *, angle_index: int = 0, vmin=None, vmax=None, ax=None):
    """Absorption density over depth (nm) and wavelength (nm)."""
    if profile.absorption is None:
        raise ValueError("the profile has no 'absorption'; ask field_profile for it with outputs=")
    z, wl = host(profile.z) * 1e9, host(wavelengths) * 1e9
    fig, ax = get_axes(ax)
    image = ax.pcolormesh(wl, z, host(profile.absorption)[angle_index].T, cmap="magma", vmin=vmin, vmax=vmax, shading="nearest")
    index = host(profile.layer_index, int)
    for i in np.flatnonzero(np.diff(index)):
        ax.axhline((z[i] + z[i + 1]) / 2, color="white", linewidth=0.8)
    ax.set(xlabel="Wavelength (nm)", ylabel="Depth (nm)")
    ax.invert_yaxis()
    fig.colorbar(image, ax=ax, label=_LABELS["absorption"])
    return fig, ax


def plot_generation(gen, *, layer_labels, angle_index: int = 0, unit="cm^-3 s^-1", log=True, ax=None):
    """Generation rate of ``tmmax.pv.generation_rate`` against the depth."""
    factor = {"cm^-3 s^-1": 1e-6, "m^-3 s^-1": 1.0}[unit]
    x = host(gen.z) * 1e9
    fig, ax = get_axes(ax)
    _bands(ax, x, host(gen.layer_index, int), layer_labels, 0)
    ax.plot(x, host(gen.rate)[angle_index] * factor, color=SERIES[1])
    if log:
        ax.set_yscale("log")
    ax.set(xlabel="Depth (nm)", ylabel=f"Generation rate ({unit.replace('^-3', '⁻³').replace('^-1', '⁻¹')})", xlim=(x.min(), x.max()))
    return fig, ax
