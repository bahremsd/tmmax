"""Dispersion of guided modes, plasmons and crystal bands."""

from __future__ import annotations

import numpy as np

from ._axes import SERIES, get_axes, host

__all__ = ["plot_dispersion_map"]


def plot_dispersion_map(wavelengths, xi, values, *, branches=None, light_lines=None, axes="xi_wl", label=None, ax=None):
    """Map of ``tmmax.experimental.modes.dispersion_map``, ``(n_xi, n_wl)``.

    Arguments
    ---------
    branches:
        Effective indices of modes on the same wavelengths, ``(n_modes, n_wl)``, as from ``follow_modes``; nan where a branch has ended.
    light_lines:
        Refractive indices, ``{"air": 1.0, "glass": 1.52}``; each is a number or an array ``(n_wl,)``.
    axes:
        ``"xi_wl"``: in-plane index over the wavelength (nm). ``"omega_kx"``: photon energy (eV) over the in-plane wavevector (1/µm).
    """
    if axes not in ("xi_wl", "omega_kx"):
        raise ValueError(f"axes must be 'xi_wl' or 'omega_kx', got {axes!r}")
    wl, xi, values = host(wavelengths), host(xi), host(values)
    if values.shape != (xi.size, wl.size):
        raise ValueError(f"values must have the shape (n_xi, n_wl) = {(xi.size, wl.size)}, got {values.shape}")
    if axes == "xi_wl":
        place = lambda index: (wl * 1e9, np.broadcast_to(index, wl.shape))
        X, Y = np.meshgrid(wl * 1e9, xi)
        labels = {"xlabel": "Wavelength (nm)", "ylabel": "In-plane index"}
    else:
        energy = 1.239841984e-6 / wl  # h c / e in eV m
        place = lambda index: (np.broadcast_to(index, wl.shape) * 2e-6 * np.pi / wl, energy)
        X, Y = xi[:, None] * 2e-6 * np.pi / wl, np.broadcast_to(energy, values.shape)
        labels = {"xlabel": "In-plane wavevector (1/µm)", "ylabel": "Photon energy (eV)"}
    fig, ax = get_axes(ax)
    image = ax.pcolormesh(X, Y, values, cmap="magma", shading="nearest" if axes == "xi_wl" else "gouraud")
    limits = {"xlim": (X.min(), X.max()), "ylim": (Y.min(), Y.max())}
    for k, branch in enumerate([] if branches is None else np.atleast_2d(np.real(np.asarray(branches)))):
        ax.plot(*place(branch), color=SERIES[5], linewidth=1.5, label="modes" if k == 0 else None)
    for k, (name, index) in enumerate((light_lines or {}).items()):
        ax.plot(*place(host(index)), color="white", linestyle=("--", ":", "-.")[k % 3], linewidth=1, label=f"light line, {name}")
    ax.set(**labels, **limits)
    fig.colorbar(image, ax=ax, label=label)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(facecolor="0.35", labelcolor="white", framealpha=0.8)
    return fig, ax
