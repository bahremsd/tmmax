"""Layer 5: pictures of results. Every function takes arrays or a result, accepts ``ax=`` and returns ``(fig, ax)``.

Nothing is shown or saved here, and matplotlib is imported only when a function runs.
"""

import importlib

_MODULES = {
    "color": ("plot_ab_plane", "plot_chromaticity_diagram", "plot_color_map", "plot_color_strip", "plot_swatches"),
    "fields": ("plot_absorption_map", "plot_field_profile", "plot_generation"),
    "manufacturing": (
        "plot_layer_ranking",
        "plot_mc_envelope",
        "plot_sensitivity_map",
        "plot_thickness_maps",
        "plot_yield_histogram",
    ),
    "materials": ("plot_nk",),
    "modes": ("plot_dispersion_map",),
    "pv": ("plot_current_losses", "plot_layer_absorption"),
    "spectra": ("plot_spectrum", "plot_spectrum_map"),
    "stack": ("plot_layer_values", "plot_stack"),
}
_LAZY = {name: module for module, names in _MODULES.items() for name in names}
__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
