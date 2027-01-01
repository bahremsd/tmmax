"""Layer 4: solar cells and photodetectors. Currents in A/m^2, lengths in metres, layers counted from 0."""

from .collection import (
    ConstantCollection,
    ExcitonDiffusionCollection,
    ExponentialCollection,
    StepCollection,
    TabulatedCollection,
)
from .generation import Generation, generation_rate
from .limits import lambertian_absorptance, max_photocurrent, responsivity, selectivity, spectral_peak
from .lookup import LUT, lookup_table
from .losses import CurrentLosses, closure_error, current_loss_breakdown, loss_rows
from .photocurrent import (
    Q,
    active_mask,
    band_currents,
    jsc,
    photon_weights,
    resolve_spectrum,
    short_circuit_current,
    to_mA_per_cm2,
)
from .quantum_efficiency import (
    QuantumEfficiency,
    apparent_iqe,
    current_from_eqe,
    eqe,
    iqe_from_measured_eqe,
)
from .tandem import (
    current_mismatch,
    smooth_min,
    subcell_currents,
    subcell_currents_from_weights,
    subcell_masks,
    two_terminal_current,
)
from .terms import JscData, jsc_term, tandem_term

__all__ = [
    "LUT",
    "ConstantCollection",
    "CurrentLosses",
    "ExcitonDiffusionCollection",
    "ExponentialCollection",
    "Generation",
    "JscData",
    "Q",
    "QuantumEfficiency",
    "StepCollection",
    "TabulatedCollection",
    "active_mask",
    "apparent_iqe",
    "band_currents",
    "closure_error",
    "current_from_eqe",
    "current_loss_breakdown",
    "current_mismatch",
    "eqe",
    "generation_rate",
    "iqe_from_measured_eqe",
    "jsc",
    "jsc_term",
    "lambertian_absorptance",
    "lookup_table",
    "loss_rows",
    "max_photocurrent",
    "photon_weights",
    "resolve_spectrum",
    "responsivity",
    "selectivity",
    "short_circuit_current",
    "smooth_min",
    "spectral_peak",
    "subcell_currents",
    "subcell_currents_from_weights",
    "subcell_masks",
    "tandem_term",
    "to_mA_per_cm2",
    "two_terminal_current",
]
