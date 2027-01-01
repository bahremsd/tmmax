"""Colour strips, colour maps, swatches and colour spaces."""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._axes import UNITS, get_axes, host

__all__ = ["plot_ab_plane", "plot_chromaticity_diagram", "plot_color_map", "plot_color_strip", "plot_swatches"]

_GAMUTS = {  # red, green, blue and white in CIE 1931 xy (IEC 61966-2-1; SMPTE EG 432-1 with the D65 white)
    "sRGB": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), (0.3127, 0.3290)),
    "P3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), (0.3127, 0.3290)),
}


def _rgb(color):
    """Displayable RGB from a ``ColorResult`` or a plain ``(..., 3)`` array."""
    rgb = getattr(color, "rgb", color)
    if rgb is None:
        raise ValueError("the colours have no RGB values; compute them with rgb_space='sRGB'")
    return np.clip(host(rgb), 0, 1)


def plot_color_strip(chart, *, ax=None, tick_every=None, mark_out_of_gamut=True, labels=None):
    """One-dimensional chart (``tmmax.color.color_vs_thickness``) as a strip; dots mark colours outside the RGB gamut."""
    x, rgb = host(chart.axes[0]) * 1e9, _rgb(chart.color)
    if rgb.ndim != 2:
        raise ValueError(f"a strip needs a chart with one axis, got the shape {rgb.shape}")
    fig, ax = get_axes(ax, (8, 1.6))
    ax.imshow(rgb[None], extent=(x[0], x[-1], 0, 1), aspect="auto", interpolation="nearest")
    outside = getattr(chart.color, "in_gamut", None)
    if mark_out_of_gamut and outside is not None and not host(outside, bool).all():
        bad = x[~host(outside, bool)]
        ax.plot(bad, np.full_like(bad, 0.05), ".", color="black", markersize=2)
    if tick_every is not None:
        ax.set_xticks(np.arange(math.ceil(x[0] / tick_every) * tick_every, x[-1] + 1e-9, tick_every))
    for position, text in (labels or {}).items():
        ax.text(position * 1e9, 1.03, text, transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Thickness (nm)")
    return fig, ax


def plot_color_map(chart, *, ax=None, extent_units="nm"):
    """Two-dimensional chart: two thicknesses, or a thickness and an angle (radians, shown in degrees)."""
    rgb = _rgb(chart.color)
    if rgb.ndim != 3:
        raise ValueError(f"a colour map needs a chart with two axes, got the shape {rgb.shape}")
    scale, unit = UNITS[extent_units]
    y, x = (host(a) for a in chart.axes)
    is_angle = x.max() > 1e-3
    x = np.rad2deg(x) if is_angle else x * scale
    fig, ax = get_axes(ax, (6, 4.5))
    ax.imshow(rgb, origin="lower", aspect="auto", interpolation="nearest", extent=(x[0], x[-1], y[0] * scale, y[-1] * scale))
    ax.set(xlabel="Angle (deg)" if is_angle else f"Second thickness ({unit})", ylabel=f"Thickness ({unit})")
    return fig, ax


def plot_swatches(colors, *, names=None, ax=None, show_lab=False):
    """Colour patches side by side."""
    rgb = np.atleast_2d(_rgb(colors))
    lab = getattr(colors, "Lab", None)
    fig, ax = get_axes(ax, (1.3 * len(rgb) + 0.4, 1.8))
    ax.imshow(rgb[None], interpolation="nearest", aspect="equal")
    for i in range(len(rgb)):
        text = [] if names is None else [names[i]]
        if show_lab and lab is not None:
            text.append("L* {:.1f}\na* {:.1f}\nb* {:.1f}".format(*np.atleast_2d(host(lab))[i]))
        if text:
            ax.text(i, 0.56, "\n".join(text), ha="center", va="top", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax


@lru_cache
def _locus(observer):
    path = (
        Path(__file__).resolve().parents[1]
        / "color"
        / "data"
        / {"CIE1931_2": "cie_1931_2deg_cmf_1nm.csv", "CIE1964_10": "cie_1964_10deg_cmf_1nm.csv"}[observer]
    )
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.reader(handle) if r and not r[0].startswith("#")]
    table = np.array([[float(v) for v in r[:4]] for r in rows if r[0].replace(".", "", 1).isdigit()])
    table = table[(table[:, 0] >= 390) & (table[:, 0] <= 700)]
    return table[:, 0], table[:, 1:3] / table[:, 1:].sum(1, keepdims=True)


def plot_chromaticity_diagram(xy=None, *, ax=None, observer="CIE1931_2", gamut="sRGB", trajectory_labels=None):
    """Spectral locus, an RGB triangle and the points or the path ``xy (n, 2)`` (the first columns of ``xyY`` also work)."""
    wl, locus = _locus(observer)
    fig, ax = get_axes(ax, (5.2, 5.4))
    ax.plot(*np.vstack([locus, locus[:1]]).T, color="0.4", linewidth=1)
    for value in range(460, 641, 20):
        i = int(np.argmin(abs(wl - value)))
        ax.annotate(str(value), locus[i], fontsize=6, color="0.4", xytext=(4, 2), textcoords="offset points")
    if gamut is not None:
        *corners, white = _GAMUTS[gamut]
        ax.plot(*np.array([*corners, corners[0]]).T, color="0.6", linewidth=1, linestyle="--", label=gamut)
        ax.plot(*white, "+", color="0.4")
        ax.legend(frameon=False, loc="upper right")
    if xy is not None:
        points = np.atleast_2d(host(xy))[:, :2]
        ax.plot(*points.T, ".-", color="black", markersize=4, linewidth=1)
        for text, point in zip(trajectory_labels or (), points):
            ax.annotate(text, point, fontsize=7, xytext=(4, -8), textcoords="offset points")
    ax.set(xlabel="x", ylabel="y", xlim=(0, 0.8), ylim=(0, 0.9), aspect="equal")
    return fig, ax


def plot_ab_plane(Lab, *, ax=None, tolerance_ellipses=None):
    """Points in the a*b* plane; ``tolerance_ellipses`` holds one ``2 x 2`` covariance (or one per point), drawn at one sigma."""
    from matplotlib.patches import Ellipse

    lab = np.atleast_2d(host(getattr(Lab, "Lab", Lab)))
    fig, ax = get_axes(ax, (4.8, 4.8))
    ax.axhline(0, color="0.8", linewidth=0.8)
    ax.axvline(0, color="0.8", linewidth=0.8)
    ax.plot(lab[:, 1], lab[:, 2], ".-" if len(lab) > 1 else "o", color="black", linewidth=1)
    if tolerance_ellipses is not None:
        for center, cov in zip(lab, np.broadcast_to(host(tolerance_ellipses), (len(lab), 2, 2))):
            values, vectors = np.linalg.eigh(cov)
            width, height = 2 * np.sqrt(np.maximum(values, 0))
            ax.add_patch(Ellipse(center[1:], width, height, angle=np.rad2deg(np.arctan2(*vectors[::-1, 0])), fill=False, color="0.4"))
    ax.set(xlabel="a*", ylabel="b*")
    ax.set_aspect("equal", adjustable="datalim")
    return fig, ax
