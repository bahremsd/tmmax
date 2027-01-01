"""Pictures of the layer sequence."""

from __future__ import annotations

import numpy as np

from ._axes import UNITS, get_axes, host

__all__ = ["plot_layer_values", "plot_stack"]


def plot_stack(thickness, materials, *, material_set=None, ax=None, label_min_fraction=0.05, thickness_unit: str | None = "nm", figsize=(8, 4)):
    """Layers as a stacked bar with a material legend; ``thickness`` in metres, the first layer at the bottom.

    Layers thinner than ``label_min_fraction`` of the stack get no thickness label. ``thickness_unit=None`` prints the numbers as they are, with "nm".
    """
    import matplotlib.pyplot as plt

    thickness = host(thickness, None) if thickness_unit is None else host(thickness) * UNITS[thickness_unit][0]
    unit = "nm" if thickness_unit is None else UNITS[thickness_unit][1]
    names = list(dict.fromkeys(materials)) if material_set is None else material_set
    color_map = plt.get_cmap("Set2", len(names))
    colors = {material: color_map(i) for i, material in enumerate(names)}
    fractions = thickness / np.sum(thickness)
    fig, ax = get_axes(ax, figsize)
    offset = 0
    for material, fraction in zip(materials, fractions):
        ax.bar(0, fraction, bottom=offset, color=colors[material], edgecolor="black", width=2, label=material)
        offset += fraction
    ax.set_xticks([])
    ax.set_yticks([])
    offset = 0
    for value, fraction in zip(thickness, fractions):
        if fraction > label_min_fraction:
            ax.text(0.5, offset + fraction / 2, f"{value:.0f} {unit}", ha="center", va="center", color="black", fontsize=7, fontweight="bold")
        offset += fraction
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 1.0)
    ax.set_title("Material Distribution and Thicknesses", fontsize=16, fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    legend = ax.legend(
        unique.values(),
        unique.keys(),
        loc="center left",
        fontsize=12,
        bbox_to_anchor=(1, 0.5),
        title="Materials",
        title_fontsize="13",
        frameon=True,
        shadow=True,
        fancybox=True,
    )
    plt.setp(legend.get_title(), fontsize=14, fontweight="bold")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(1.5)
    return fig, ax


def plot_layer_values(
    thickness, values, *, ax=None, cmap="hot", norm=None, colorbar=True, colorbar_label="Distribution Value", title=None, figsize=(10, 6)
):
    """Colour every layer by one number (a mean field, an absorbed fraction, a sensitivity)."""
    import matplotlib
    import matplotlib.pyplot as plt

    thickness, values = host(thickness, None), host(values, None)
    if len(thickness) != len(values):
        raise ValueError(f"values needs one entry per layer: {len(thickness)} layers, {len(values)} values")
    norm = plt.Normalize(vmin=values.min(), vmax=values.max()) if norm is None else norm
    cmap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    fig, ax = get_axes(ax, figsize)
    edges = np.concatenate(([0], np.cumsum(thickness)))
    for i, value in enumerate(values):
        ax.fill_betweenx([edges[i], edges[i + 1]], 0, 1, color=cmap(norm(value)), edgecolor="black", linewidth=1)
    if title is not None:
        ax.set_title(title, fontsize=16, fontweight="bold")
    if colorbar:
        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array([])
        fig.colorbar(mappable, ax=ax, orientation="vertical").set_label(colorbar_label)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    return fig, ax
