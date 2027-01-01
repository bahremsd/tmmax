"""Layer 4: colour of coatings. XYZ runs from 0 to 100, angles are radians, hue is in degrees. Tables load on first use."""

import importlib

_MODULES = {
    "adaptation": ("adaptation_matrix", "chromatic_adaptation"),
    "angle": ("AngleColorReport", "angle_color_stability", "lab_angle_derivative"),
    "charts": (
        "ColorChart",
        "chart_trajectory",
        "color_map_from_thickness_field",
        "color_map_two_layers",
        "color_vs_thickness",
        "color_vs_thickness_and_angle",
    ),
    "difference": ("delta_E2000", "delta_E2000_squared", "delta_E76", "delta_E94", "delta_E_CMC"),
    "illuminants": (
        "daylight_chromaticity",
        "daylight_illuminant",
        "daylight_spd",
        "illuminant_from_arrays",
        "planck_illuminant",
    ),
    "merit": (
        "color_target_loss",
        "color_target_term",
        "hue_chroma_loss",
        "hue_chroma_term",
        "luminous_target_loss",
        "luminous_term",
        "pattern_invisibility_loss",
    ),
    "photometry": (
        "cie_damage_factor",
        "damage_weights",
        "luminous_reflectance",
        "luminous_transmittance",
        "photometric_weights",
        "solar_direct_absorptance",
        "solar_direct_reflectance",
        "solar_direct_transmittance",
        "solar_weights",
        "uv_transmittance",
        "uv_weights",
        "weighted_average",
    ),
    "rgb": ("RGBResult", "RGB_to_XYZ", "XYZ_to_RGB", "display_error", "normalise_brightness", "rgb_to_hex"),
    "sensitivity": (
        "ColorMonteCarlo",
        "ColorObservable",
        "ColorSensitivity",
        "Ellipsoid",
        "WorstCase",
        "color_ellipsoid",
        "color_jacobian",
        "color_monte_carlo",
        "color_sensitivity_linear",
        "color_worst_case",
    ),
    "spaces": (
        "LCh_to_Lab",
        "Lab_to_LCh",
        "Lab_to_XYZ",
        "XYZ_to_Lab",
        "XYZ_to_Luv",
        "XYZ_to_uv_prime",
        "XYZ_to_xyY",
        "xyY_to_XYZ",
    ),
    "stack_color": (
        "ColorRangeWarning",
        "ColorResult",
        "check_color_range",
        "color_of",
        "color_report",
        "color_setup",
        "spectrum_to_color",
    ),
    "weights": ("ColorimetricWeights", "emission_to_XYZ", "make_colorimetric_weights", "spectrum_to_XYZ"),
}
_LAZY = {name: module for module, names in _MODULES.items() for name in names}
__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY})
