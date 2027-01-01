"""Monte Carlo envelopes, sensitivities, yield and thickness maps."""

from __future__ import annotations

import numpy as np

from ._axes import SERIES, UNITS, get_axes, host, row

__all__ = ["plot_layer_ranking", "plot_mc_envelope", "plot_sensitivity_map", "plot_thickness_maps", "plot_yield_histogram"]


def _pick(tree, quantity):
    if isinstance(tree, dict):
        return tree[quantity]
    return getattr(tree, quantity) if hasattr(tree, quantity) else tree


def plot_mc_envelope(wavelengths, mc, *, quantity="R", angle_index: int = 0, ax=None, show_samples: int = 0, unit="nm"):
    """Nominal spectrum, mean and the outermost pair of quantiles of ``tmmax.manufacturing.monte_carlo``."""
    if mc.quantiles is None:
        raise ValueError("the result has no quantiles; run monte_carlo with levels=(0.05, 0.95)")
    scale, text = UNITS[unit]
    x = host(wavelengths) * scale
    levels = host(mc.levels)
    bands = host(_pick(mc.quantiles, quantity))
    order = np.argsort(levels)
    fig, ax = get_axes(ax)
    low, high = (row(bands[i], angle_index) for i in (order[0], order[-1]))
    ax.fill_between(x, low, high, color=SERIES[5], alpha=0.4, linewidth=0, label=f"{levels[order[0]]:.0%} to {levels[order[-1]]:.0%} of all parts")
    if show_samples and mc.samples is not None:
        for sample in host(_pick(mc.samples, quantity))[:show_samples]:
            ax.plot(x, sample[angle_index], color="0.6", linewidth=0.5)
    ax.plot(x, row(_pick(mc.nominal, quantity), angle_index), color="black", label="Nominal")
    ax.plot(x, row(_pick(mc.mean, quantity), angle_index), color=SERIES[0], linestyle="--", label="Mean")
    ax.set(xlabel=f"Wavelength ({text})", ylabel=quantity, xlim=(x.min(), x.max()))
    ax.legend(frameon=False)
    return fig, ax


def plot_sensitivity_map(wavelengths, jac, *, layer_labels=None, relative=False, angle_index: int = 0, ax=None, cmap="RdBu_r"):
    """``dR/dd`` of every layer, ``jac (n_angles, n_wl, N)``, on a colour scale that is symmetric about zero."""
    values = row(jac, angle_index).T * (1.0 if relative else 1e-9)
    limit = np.abs(values).max() or 1.0
    fig, ax = get_axes(ax)
    x, layers = host(wavelengths) * 1e9, np.arange(values.shape[0])
    image = ax.pcolormesh(x, layers, values, cmap=cmap, vmin=-limit, vmax=limit, shading="nearest")
    ax.set(xlabel="Wavelength (nm)", ylabel="Layer")
    ax.set_yticks(layers, layers if layer_labels is None else layer_labels)
    ax.invert_yaxis()
    fig.colorbar(image, ax=ax, label="Change per relative thickness error" if relative else "Change per nm")
    return fig, ax


def plot_layer_ranking(rank, *, layer_labels=None, ax=None, top=None):
    """Bars of ``layer_sensitivity_ranking``, the most critical layer first."""
    order, score = host(rank.order, int)[:top], host(rank.score)
    fig, ax = get_axes(ax)
    names = [str(i) if layer_labels is None else layer_labels[i] for i in order]
    ax.bar(np.arange(len(order)), score[order], color=SERIES[0])
    ax.set_xticks(np.arange(len(order)), names)
    ax.set(xlabel="Layer", ylabel="Effect of its thickness error")
    return fig, ax


def plot_yield_histogram(values, *, limits=None, yield_result=None, bins=50, ax=None):
    """Histogram of one number per part with its specification ``limits=(low, high)`` (``None`` for an open side)."""
    fig, ax = get_axes(ax)
    ax.hist(host(values).ravel(), bins=bins, color=SERIES[5])
    for limit in limits or ():
        if limit is not None:
            ax.axvline(limit, color=SERIES[1], linestyle="--")
    if yield_result is not None:
        y, lo, hi = (float(v) for v in yield_result[:3])
        ax.set_title(f"Yield {y:.1%} ({lo:.1%} to {hi:.1%})")
    ax.set(xlabel="Value", ylabel="Number of parts")
    return fig, ax


def plot_thickness_maps(maps, *, layers=None, extent=None, ncols=3, share_scale=False, cmap="viridis"):
    """Thickness maps ``(ny, nx, N)`` of a coated part, one panel per layer; ``extent`` in metres. Returns ``(fig, axes)``."""
    import matplotlib.pyplot as plt

    maps = host(maps) * 1e9
    layers = range(maps.shape[-1]) if layers is None else layers
    rows = -(-len(layers) // ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(3.2 * ncols, 2.8 * rows), squeeze=False, layout="constrained")
    limits = {"vmin": np.nanmin(maps), "vmax": np.nanmax(maps)} if share_scale else {}
    for ax, layer in zip(axes.flat, layers):
        image = ax.imshow(maps[..., layer], origin="lower", cmap=cmap, extent=None if extent is None else [1e3 * v for v in extent], **limits)
        ax.set_title(f"Layer {layer}")
        fig.colorbar(image, ax=ax, label="nm")
        if extent is not None:
            ax.set(xlabel="mm", ylabel="mm")
    for ax in axes.flat[len(layers) :]:
        ax.remove()
    return fig, axes
