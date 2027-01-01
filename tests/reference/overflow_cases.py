"""Case definitions shared by the FIX-04 generator and the overflow tests.

Real-material stacks are labelled by their ``tmmax`` database names; the sweep
uses three synthetic constant-index media built by the generator itself.
"""

from __future__ import annotations

import math
from typing import NamedTuple

LAMBDA = 550e-9
DEG30 = math.radians(30.0)


class OverflowCase(NamedTuple):
    id: str
    names: tuple[str, ...]
    thickness_m: tuple[float, ...]
    wavelengths_m: tuple[float, ...]
    angles_rad: tuple[float, ...]
    polarization: str
    incoherent: tuple[bool, ...] | None = None

    @property
    def n_layers(self) -> int:
        return len(self.thickness_m)

    def coherency(self):
        if self.incoherent is None:
            return None
        return ["i"] + ["i" if flag else "c" for flag in self.incoherent] + ["i"]


def _hl_h(pairs: int) -> tuple[tuple[str, ...], tuple[float, ...]]:
    names = ["Air"]
    thickness = []
    for _ in range(pairs):
        names += ["TiO2", "SiO2"]
        thickness += [57.2e-9, 94.2e-9]
    names += ["TiO2", "Air"]
    thickness += [57.2e-9]
    return tuple(names), tuple(thickness)


_GE50_NAMES = ("Air", "Ge", "SiO2")
_QW200_NAMES, _QW200_THICK = _hl_h(200)
_QW500_NAMES, _QW500_THICK = _hl_h(500)

CASES = {
    "overflow_ge50_s": OverflowCase("overflow_ge50_s", _GE50_NAMES, (50e-6,), (LAMBDA,), (0.0,), "s"),
    "overflow_ge50_p": OverflowCase("overflow_ge50_p", _GE50_NAMES, (50e-6,), (LAMBDA,), (0.0,), "p"),
    "overflow_qw200": OverflowCase("overflow_qw200", _QW200_NAMES, _QW200_THICK, (LAMBDA,), (0.0,), "s"),
    "overflow_qw500": OverflowCase("overflow_qw500", _QW500_NAMES, _QW500_THICK, (LAMBDA,), (0.0,), "s"),
    # TIR: lossless TiO2 incidence (k = 0 at 550 nm), air layer beyond the
    # critical angle. max|Im delta| ~ 97 at 12 um, so Byrnes sees a real
    # in-plane wavevector (k_inc = 0).
    "overflow_evanescent": OverflowCase(
        "overflow_evanescent",
        ("TiO2", "Air", "TiO2"),
        (12e-6,),
        (LAMBDA,),
        (DEG30,),
        "s",
    ),
    # 35 < max|Im delta| ~ 43.6 < 88, so master is finite here.
    "overflow_midabs_ge": OverflowCase(
        "overflow_midabs_ge",
        _GE50_NAMES,
        (1.5e-6,),
        (LAMBDA,),
        (0.0,),
        "s",
    ),
    # Incoherent path: the coherent group is one thick Ge layer, so
    # reflect_transmit.compute_coh_r_t_magnitudes_incoh_film sees |Im delta| > 88.
    "overflow_incoh_ge": OverflowCase(
        "overflow_incoh_ge",
        ("Air", "SiO2", "Ge", "SiO2", "Air"),
        (2000e-9, 50e-6, 2000e-9),
        (LAMBDA,),
        (0.0,),
        "s",
        incoherent=(True, False, True),
    ),
}

#: Cases whose master (before) output is finite and must be kept for the
#: 35 < |Im delta| < 88 comparison.
BEFORE_IDS = ("overflow_midabs_ge",)

#: Synthetic sweep media: (name, complex nk).
SWEEP_MATERIALS = {
    "air": 1.0 + 0j,
    "A": 10.0 + 0j,
    "B": 1.2 + 0j,
    "C": 1.5 + 0.2j,
}
SWEEP_NAMES = ("air", "A", "B", "C")
