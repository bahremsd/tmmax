"""Where the light goes: stacked layer absorption and current losses."""

from __future__ import annotations

import numpy as np

from ._axes import ROLE_COLORS, SERIES, UNITS, get_axes, host, layer_colors, row

__all__ = ["plot_current_losses", "plot_layer_absorption"]


def plot_layer_absorption(
    absorption, wavelengths, *, layer_labels, active_layers=(), angle_index: int = 0, stacked=True, ax=None, wavelength_unit="nm", colors=None
):
    """Reflection, absorption of every layer and transmission against the wavelength.

    Stacked areas add up to 1. A hatched gap appears where they do not (for example with an absorbing exit medium that was not counted).
    """
    scale, unit = UNITS[wavelength_unit]
    x = host(wavelengths) * scale
    R, T, A = (row(v, angle_index) for v in (absorption.R, absorption.T, absorption.A))
    if len(layer_labels) != A.shape[-1]:
        raise ValueError(f"layer_labels needs {A.shape[-1]} names, got {len(layer_labels)}")
    colors = layer_colors(A.shape[-1], active_layers) if colors is None else colors
    fig, ax = get_axes(ax)
    if stacked:
        parts = np.vstack([R, A.T, T])
        shades = [ROLE_COLORS["reflection"], *colors, ROLE_COLORS["transmission"]]
        ax.stackplot(x, parts, labels=["Reflection", *layer_labels, "Transmission"], colors=shades, linewidth=0)
        top = parts.sum(0)
        if np.any(top < 1 - 1e-3):
            ax.fill_between(x, top, 1, facecolor=ROLE_COLORS["missing"], edgecolor="black", hatch="//", linewidth=0, label="Not accounted for")
        ax.set_ylim(0, 1)
    else:
        for name, values, color in zip(layer_labels, A.T, colors):
            ax.plot(x, values, color=color, label=name)
        ax.plot(x, R, color="0.4", linestyle="--", label="Reflection")
    ax.set(xlabel=f"Wavelength ({unit})", ylabel="Fraction of the incident power", xlim=(x.min(), x.max()))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig, ax


def plot_current_losses(losses, *, layer_labels, angle_index: int = 0, unit="mA/cm2", ax=None):
    """Horizontal bars of the collected current and of every loss (``tmmax.pv.current_loss_breakdown``)."""
    factor = {"mA/cm2": 0.1, "A/m2": 1.0}[unit]
    entries = [("Reflection", row(losses.reflection, angle_index)), ("Transmission", row(losses.transmission, angle_index))]
    for text, values in (("parasitic", losses.parasitic), ("uncollected", losses.uncollected), ("collected", losses.active)):
        entries += [(f"{name} ({text})", v) for name, v in zip(layer_labels, row(values, angle_index), strict=True) if v > 0]
    names, values = [n for n, _ in entries], [float(v) * factor for _, v in entries]
    fig, ax = get_axes(ax)
    bars = ax.barh(names, values, color=[SERIES[2] if "(collected)" in n else ROLE_COLORS["reflection"] for n in names])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.invert_yaxis()
    ax.set_xlabel("Current density (" + {"mA/cm2": "mA/cm²", "A/m2": "A/m²"}[unit] + ")")
    ax.margins(x=0.12)
    return fig, ax
