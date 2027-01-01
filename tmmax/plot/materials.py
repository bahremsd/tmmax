"""Optical constants."""

from __future__ import annotations

import numpy as np

from ._axes import SERIES, UNITS, get_axes, host

__all__ = ["plot_nk"]


def plot_nk(materials, wavelength_m=None, *, x="wavelength", log_k=False, ax=None, wavelength_unit="nm", n_points: int = 400):
    """``n`` (solid, left axis) and ``k`` (dashed, right axis) of materials or material names.

    Without ``wavelength_m`` every material is drawn over its own data range; ``x="energy"`` uses eV.
    """
    from .. import units
    from ..materials import nk
    from ..materials.types import MaterialMeta

    if isinstance(materials, str) or hasattr(materials, "meta"):
        materials = [materials]
    scale, unit = UNITS[wavelength_unit]
    fig, ax = get_axes(ax)
    right = ax.twinx()
    for i, material in enumerate(materials):
        if isinstance(material, str):
            from ..io import load_material

            name, material = material, load_material(material)
        else:
            name = getattr(material, "meta", MaterialMeta()).name or type(material).__name__
        meta = getattr(material, "meta", MaterialMeta())
        low, high = meta.wl_min_m, meta.wl_max_m
        if wavelength_m is None:
            wl = np.geomspace(low, high, n_points) if 0 < low < high < np.inf else np.linspace(300e-9, 1200e-9, n_points)
        else:
            wl = host(wavelength_m)
            wl = wl[(wl >= low) & (wl <= high)]
        z = np.asarray(nk(material, wl))
        axis = units.HC_EV_M / wl if x == "energy" else wl * scale
        ax.plot(axis, z.real, color=SERIES[i % len(SERIES)], label=name)
        right.plot(axis, z.imag, color=SERIES[i % len(SERIES)], linestyle="--")
    if log_k:
        right.set_yscale("log")
    ax.set(xlabel="Photon energy (eV)" if x == "energy" else f"Wavelength ({unit})", ylabel="n (solid)")
    right.set_ylabel("k (dashed)")
    ax.legend(frameon=False)
    return fig, ax
