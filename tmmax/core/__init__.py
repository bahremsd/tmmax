"""Layer 0 of the package: pure transfer-matrix kernels.

Rules (see ``docs/source/dev/extension_contract.rst``):

- arrays in, arrays out; no files, network, printing, warnings or global state;
- imports only ``jax``, ``numpy`` (static metadata) and ``tmmax.core.*``;
- dtypes follow the inputs, nothing here fixes float32 or complex64.
"""

from .batch import estimate_memory, evaluate, suggest_chunk_size, to_grid
from .coherent import STATIC_ARGNAMES, coherent, coherent_point, reverse_stack
from .diagnostics import Diagnostics, point_diagnostics
from .incoherent import IncoherentIntensities, IntensityElement, incoherent, incoherent_point
from .interfaces import (
    InterfaceCoeffs,
    RoughParams,
    SheetParams,
    fresnel_coefficients,
    rough_coefficients,
    sheet_coefficients,
    stack_interfaces,
)
from .kz import normal_q, q0_from_angle, xi_from_angle
from .types import (
    OUTPUT_NAMES,
    CoreResult,
    LayerAmplitudes,
    PolPair,
    absorptance,
    average_polarization,
    check_outputs,
    normalize_polarization,
    unpolarized,
)

__all__ = [
    "OUTPUT_NAMES",
    "STATIC_ARGNAMES",
    "CoreResult",
    "Diagnostics",
    "IncoherentIntensities",
    "IntensityElement",
    "InterfaceCoeffs",
    "LayerAmplitudes",
    "PolPair",
    "RoughParams",
    "SheetParams",
    "absorptance",
    "average_polarization",
    "check_outputs",
    "coherent",
    "coherent_point",
    "estimate_memory",
    "evaluate",
    "fresnel_coefficients",
    "incoherent",
    "incoherent_point",
    "normal_q",
    "normalize_polarization",
    "q0_from_angle",
    "point_diagnostics",
    "reverse_stack",
    "rough_coefficients",
    "sheet_coefficients",
    "stack_interfaces",
    "suggest_chunk_size",
    "to_grid",
    "unpolarized",
    "xi_from_angle",
]
