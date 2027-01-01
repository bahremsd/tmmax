"""TMMax: High-performance modeling of multilayer thin-film structures using transfer matrix method with JAX

Start with ``make_stack`` and ``spectrum``. Metres, radians and ``n + 1j * k`` everywhere. Rules, recipes and a list of all functions, written for coding agents
and for people in a hurry: ``tmmax guide`` in a shell, or the files in ``tmmax/.agents/skills/tmmax``.
"""

__version__ = "2.0.0"

description = "tmmax is a computational library for modelling reflection and transmission of planar multilayer thin films with the transfer matrix method in JAX. It provides one TMM solver for coherent and incoherent stacks in s and p polarization, a material database, and a thickness-sensitivity helper."

from os import path

nk_data_dir = path.join(path.dirname(__file__), "nk_data")

import importlib
from typing import TYPE_CHECKING

# Public name -> module that defines it (PEP 562). Never import a submodule eagerly
# here: ``import tmmax`` must stay free of JAX. The function ``tmm`` must not be listed,
# it would hide the submodule ``tmmax.tmm``.
_LAZY = {
    "show_versions": "._versions",
    "Constant": ".materials",
    "PolPair": ".api",
    "Spectrum": ".api",
    "Stack": ".api",
    "Tabulated": ".materials",
    "make_stack": ".api",
    "nk": ".materials",
    "resolve_nk": ".materials",
    "spectrum": ".api",
    "tabulate": ".api",
    "thick_substrate": ".api",
}

# Sub-packages reached as attributes, for example ``tmmax.materials.Constant``.
_LAZY_MODULES = frozenset(
    {
        "batch",
        "color",
        "core",
        "design",
        "diagnostics",
        "ellipsometry",
        "experimental",
        "fields",
        "fit",
        "interlayers",
        "io",
        "manufacturing",
        "materials",
        "measurement",
        "optim",
        "plasmonics",
        "plot",
        "profiles",
        "pv",
        "roots",
        "roughness",
        "sheets",
        "spectra",
        "stack",
        "thermal",
        "ultrafast",
        "units",
        "validate",
    }
)


def __getattr__(name):
    if name in _LAZY:
        obj = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = obj
        return obj
    if name in _LAZY_MODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY, *_LAZY_MODULES})


if TYPE_CHECKING:
    from ._versions import show_versions
    from .api import PolPair, Spectrum, Stack, make_stack, spectrum, tabulate, thick_substrate
    from .materials import Constant, Tabulated, nk, resolve_nk
