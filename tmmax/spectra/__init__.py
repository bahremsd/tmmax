"""Layer 1: light sources, spectral tables and exact spectral integration. Data loads on first use."""

import importlib

_LAZY = {
    "AtmosphereTable": "atmosphere",
    "GridReport": "grid",
    "SourceSpectrum": "types",
    "SpectralGridWarning": "grid",
    "StepAdvice": "grid",
    "am15d": "loaders",
    "am15g": "loaders",
    "atmospheric_emissivity": "atmosphere",
    "box_atmosphere": "atmosphere",
    "check_grid": "grid",
    "g173_extraterrestrial": "loaders",
    "integrate": "weights",
    "interp_to": "solar",
    "make_spectral_weights": "weights",
    "photon_flux": "solar",
    "photon_flux_table": "solar",
    "planck_band_fraction": "planck",
    "planck_radiance_freq": "planck",
    "planck_radiance_wl": "planck",
    "recommended_step": "grid",
    "scale_spectrum": "solar",
    "spectral_weights": "weights",
    "spectrum_from_arrays": "solar",
    "steps_per_fringe": "grid",
    "total_irradiance": "solar",
    "transmittance_at": "atmosphere",
    "uniform_grid": "grid",
    "weights_coverage": "weights",
}
__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY})
