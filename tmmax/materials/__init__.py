"""Layer 1: materials as immutable pytrees, their pure ``nk`` rule, and host-side table checks."""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cody import CodyLorentz, cody_lorentz
    from .composition import CompositionPoint, CompositionSeries, at_composition, composition_nk, composition_series
    from .construct import constant, from_arrays
    from .evaluate import in_range, is_material, nk, resolve_nk, tabulate_materials
    from .interp import make_tabulated
    from .kk import KKOperator, KKReport, check_passivity, eps1_from_eps2, kk_check, make_kk_operator
    from .mixtures import Mixture, mixture, porous
    from .models import Cauchy, DrudeLorentz, Sellmeier, TaucLorentz
    from .smooth import SmoothnessReport, check_smooth_for_derivatives, find_dispersion_kinks, smooth_material
    from .thermo import (
        PhaseChange,
        SchottThermal,
        TempSellmeier,
        TempSeries,
        ThermoOptic,
        at_temperature,
        has_thermal_data,
        phase_fraction,
        temperature_series,
    )
    from .types import Constant, Gridded, MaterialMeta, Tabulated

# module -> public names, loaded on first use: the table checks must run without JAX
_MODULES = {
    "cody": (
        "CodyLorentz",
        "cody_lorentz",
    ),
    "composition": (
        "CompositionPoint",
        "CompositionSeries",
        "at_composition",
        "composition_nk",
        "composition_series",
    ),
    "construct": (
        "constant",
        "from_arrays",
    ),
    "evaluate": (
        "in_range",
        "is_material",
        "nk",
        "resolve_nk",
        "tabulate_materials",
    ),
    "interp": ("make_tabulated",),
    "kk": (
        "KKOperator",
        "KKReport",
        "check_passivity",
        "eps1_from_eps2",
        "kk_check",
        "make_kk_operator",
    ),
    "mixtures": (
        "Mixture",
        "mixture",
        "porous",
    ),
    "models": (
        "Cauchy",
        "DrudeLorentz",
        "Sellmeier",
        "TaucLorentz",
    ),
    "smooth": (
        "SmoothnessReport",
        "check_smooth_for_derivatives",
        "find_dispersion_kinks",
        "smooth_material",
    ),
    "thermo": (
        "PhaseChange",
        "SchottThermal",
        "TempSellmeier",
        "TempSeries",
        "ThermoOptic",
        "at_temperature",
        "has_thermal_data",
        "phase_fraction",
        "temperature_series",
    ),
    "types": (
        "Constant",
        "Gridded",
        "MaterialMeta",
        "Tabulated",
    ),
}
_WHERE = {name: module for module, names in _MODULES.items() for name in names}

__all__ = [
    "Cauchy",
    "CodyLorentz",
    "CompositionPoint",
    "CompositionSeries",
    "Constant",
    "DrudeLorentz",
    "Gridded",
    "KKOperator",
    "KKReport",
    "MaterialMeta",
    "Mixture",
    "PhaseChange",
    "SchottThermal",
    "Sellmeier",
    "SmoothnessReport",
    "Tabulated",
    "TaucLorentz",
    "TempSellmeier",
    "TempSeries",
    "ThermoOptic",
    "at_composition",
    "at_temperature",
    "check_passivity",
    "check_smooth_for_derivatives",
    "cody_lorentz",
    "composition_nk",
    "composition_series",
    "constant",
    "eps1_from_eps2",
    "find_dispersion_kinks",
    "from_arrays",
    "has_thermal_data",
    "in_range",
    "is_material",
    "kk_check",
    "make_kk_operator",
    "make_tabulated",
    "mixture",
    "nk",
    "phase_fraction",
    "porous",
    "resolve_nk",
    "smooth_material",
    "tabulate_materials",
    "temperature_series",
]


def __getattr__(name):
    if name in _MODULES or name in ("presets", "range_check", "validate"):
        return importlib.import_module(f".{name}", __name__)
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = globals()[name] = getattr(importlib.import_module(f".{_WHERE[name]}", __name__), name)
    return value


def __dir__():
    return sorted({*globals(), *__all__})
