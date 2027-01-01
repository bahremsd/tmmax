"""Core reference cases: analytic limits and Byrnes cross-checks.

Case ids are stable and referenced by the test modules and by the provenance
JSON of each frozen reference. Importing this module populates ``REGISTRY``.
"""

from __future__ import annotations

import math

import numpy as np

from reference.registry import RefCase, StackSpec, register

TWO_PI = 2.0 * math.pi
LAMBDA_0 = 550e-9

QUICKSTART_NAMES = ("Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2")
QUICKSTART_THICKNESS = (630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9)
INCOH_THICKNESS = (2000e-9, 100e-9, 2000e-9, 100e-9, 2000e-9, 100e-9)
INCOH_COHERENCY = (True, False, True, False, True, False)

TIO2_QW = 57.2e-9
SIO2_QW = 94.2e-9

_GLASS = 1.5
_SUB225 = 2.25
_H = 2.3
_L = 1.45
_SUB152 = 1.52
_ABS = 1.5 + 0.001j
_ABS_A = 1.5 + 0.00527j
_ABS_B = 1.5 + 0.00156j
#: Weak absorption over 0.5 m: P = 0.30 (0 rad) / 0.27 (0.6 rad), so the phase
#: average of the coherent slab approaches the incoherent result to ~6e-8.
_ABS_WEAK = 1.5 + 1.0541e-7j

_SYNTHETIC_BASE = {
    "air": 1.0 + 0j,
    "glass": _GLASS + 0j,
    "sub225": _SUB225 + 0j,
    "H": _H + 0j,
    "L": _L + 0j,
    "sub152": _SUB152 + 0j,
    "abs": _ABS,
    "absA": _ABS_A,
    "absB": _ABS_B,
    "absweak": _ABS_WEAK,
    # FIX-02 cross-code constants. The SPR set is the owner-approved one; the
    # sample6 set and its grid are read from the installed tmm 0.2.0 example.
    "spr_glass": 1.517 + 0j,
    "au_spr": 0.18344 + 3.4332j,
    "water": 1.333 + 0j,
    "s6_prism": 1.517 + 0j,
    "s6_cr": 3.719 + 4.362j,
    "s6_au": 0.130 + 3.162j,
    "s6_air": 1.0 + 0j,
    # Gain substrate. The film constant reproduces the guide's published
    # (R, T) = (0.0337, 0.966) at normal incidence, see REPORT.md.
    "gain_sio2": 1.4755 + 0j,
    "gain_exit": 1.5 - 0.01j,
}


def deg(angle):
    return angle * math.pi / 180.0


def _syn(names, thickness, incoherent=None):
    used = {}
    for name in names:
        used[name] = _SYNTHETIC_BASE[name]
    return StackSpec(
        tuple(names),
        tuple(thickness),
        None if incoherent is None else tuple(incoherent),
        tuple(used.items()),
    )


def _real(names, thickness, incoherent=None):
    return StackSpec(
        tuple(names),
        tuple(thickness),
        None if incoherent is None else tuple(incoherent),
        None,
    )


def _qw_mirror(num_pairs, *, bug=None):
    names = ["air"]
    thickness = []
    for _ in range(num_pairs):
        names += ["H", "L"]
        thickness += [LAMBDA_0 / (4 * _H), LAMBDA_0 / (4 * _L)]
    names += ["H", "sub152"]
    thickness += [LAMBDA_0 / (4 * _H)]
    return register(
        RefCase(
            id=f"qw_mirror_n{num_pairs}",
            kind="analytic",
            stack=_syn(names, thickness),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=2 * num_pairs + 1,
            bug=bug,
        )
    )


def _qw_stack(layers):
    names = ["Air"]
    thickness = []
    for index in range(layers):
        if index % 2 == 0:
            names.append("TiO2")
            thickness.append(TIO2_QW)
        else:
            names.append("SiO2")
            thickness.append(SIO2_QW)
    names.append("Air")
    return names, thickness


def _define():
    # Fresnel single interface: the finite layer equals the exit material.
    for pol in ("s", "p"):
        register(
            RefCase(
                id=f"fresnel_iface_{pol}",
                kind="analytic",
                stack=_real(["Air", "TiO2", "TiO2"], [100e-9]),
                wavelengths_m=(LAMBDA_0,),
                angles_rad=tuple(deg(a) for a in (0, 15, 30, 45, 60, 75, 85, 89)),
                polarization=pol,
                n_layers=1,
            )
        )
    register(
        RefCase(
            id="brewster_p",
            kind="analytic",
            stack=_real(["Air", "TiO2", "TiO2"], [100e-9]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),  # the test computes arctan(n1/n0) from live nk
            polarization="p",
            n_layers=1,
        )
    )

    # Issue #47: s == p at normal incidence.
    for pol in ("s", "p"):
        register(
            RefCase(
                id=f"issue47_lossless_{pol}",
                kind="analytic",
                stack=_syn(["air", "glass", "air"], [1e-3], [True]),
                wavelengths_m=(LAMBDA_0,),
                angles_rad=(0.0,),
                polarization=pol,
                n_layers=1,
            )
        )

    # Airy film.
    for pol in ("s", "p"):
        register(
            RefCase(
                id=f"airy_film_{pol}",
                kind="analytic",
                stack=_real(["Air", "TiO2", "SiO2"], [100e-9]),
                wavelengths_m=(500e-9, 550e-9, 600e-9),
                angles_rad=tuple(deg(a) for a in (0, 30, 60)),
                polarization=pol,
                n_layers=1,
            )
        )

    # Quarter-wave AR and half-wave absentee.
    register(
        RefCase(
            id="qw_ar",
            kind="analytic",
            stack=_syn(["air", "glass", "sub225"], [LAMBDA_0 / (4 * _GLASS)]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
        )
    )
    register(
        RefCase(
            id="halfwave_absentee",
            kind="analytic",
            stack=_syn(["air", "glass", "sub225"], [LAMBDA_0 / (2 * _GLASS)]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
        )
    )

    # Quarter-wave mirrors.
    for num_pairs in (5, 10, 20, 50, 100):
        _qw_mirror(num_pairs)
    for num_pairs in (200, 250):
        _qw_mirror(num_pairs, bug="deep_stack_nan")

    # Fabry-Perot.
    register(
        RefCase(
            id="fabry_perot",
            kind="analytic",
            stack=_syn(["air", "glass", "air"], [1e-6]),
            wavelengths_m=(500e-9, 525e-9, 550e-9, 575e-9, 600e-9),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
        )
    )

    # Incoherent slab.
    register(
        RefCase(
            id="incoh_lossless",
            kind="analytic",
            stack=_syn(["air", "glass", "air"], [1e-3], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
        )
    )
    register(
        RefCase(
            id="incoh_absorbing",
            kind="analytic",
            stack=_syn(["air", "abs", "air"], [1e-5], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
            bug="incoh_absorbing",
        )
    )
    register(
        RefCase(
            id="incoh_absorbing_real",
            kind="analytic",
            stack=_real(["Air", "ITO", "Air"], [100e-9], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
            bug="incoh_absorbing",
        )
    )

    # FIX-03: incoherent pass-factor layouts against frozen Byrnes inc_tmm.
    # P(0 rad, 0.6 rad) of each absorbing layer (10 um, n = 1.5):
    #   abs  k=0.001   -> P = 0.796, 0.781
    #   absA k=0.00527 -> P = 0.300, 0.273
    #   absB k=0.00156 -> P = 0.700, 0.681
    _layouts = {
        "1": (["air", "abs", "air"], [10e-6], [True]),
        "01": (["air", "glass", "abs", "air"], [1e-6, 10e-6], [False, True]),
        "10": (["air", "abs", "glass", "air"], [10e-6, 1e-6], [True, False]),
        "010": (
            ["air", "glass", "abs", "glass", "air"],
            [1e-6, 10e-6, 1e-6],
            [False, True, False],
        ),
        "AB": (
            ["air", "absA", "glass", "absB", "air"],
            [10e-6, 1e-6, 10e-6],
            [True, False, True],
        ),
    }
    for layout, (names, thickness, incoherent) in _layouts.items():
        for polarization in ("s", "p"):
            register(
                RefCase(
                    id=f"incoh_layout{layout}_{polarization}",
                    kind="cross_code",
                    stack=_syn(names, thickness, incoherent),
                    wavelengths_m=(LAMBDA_0,),
                    angles_rad=(0.0, 0.6),
                    polarization=polarization,
                    n_layers=len(thickness),
                )
            )

    # FIX-03 analytic companions: Beer-Lambert, phase-average identity, opacity.
    register(
        RefCase(
            id="incoh_beer_lambert",
            kind="analytic",
            stack=_syn(["air", "abs", "air"], [10e-6], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0, 0.6),
            polarization="s",
            n_layers=1,
        )
    )
    register(
        RefCase(
            id="incoh_phase_avg_abs",
            kind="analytic",
            stack=_syn(["air", "absweak", "air"], [0.5], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0, 0.6),
            polarization="s",
            n_layers=1,
        )
    )
    for polarization in ("s", "p"):
        register(
            RefCase(
                id=f"opaque_wafer_{polarization}",
                kind="analytic",
                stack=_real(["Air", "Ge", "Air"], [50e-6], [True]),
                wavelengths_m=(LAMBDA_0,),
                angles_rad=(0.0, 0.6),
                polarization=polarization,
                n_layers=1,
            )
        )
    register(
        RefCase(
            id="opaque_double_s",
            kind="analytic",
            stack=_real(["Air", "Ge", "Ge", "Air"], [50e-6, 50e-6], [True, True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0, 0.6),
            polarization="s",
            n_layers=2,
        )
    )
    register(
        RefCase(
            id="phase_avg_lossless",
            kind="analytic",
            stack=_syn(["air", "glass", "air"], [1e-6], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
        )
    )
    # Opaque Ge.
    register(
        RefCase(
            id="opaque_ge",
            kind="analytic",
            stack=_real(["Air", "Ge", "Air"], [50e-6]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
            bug="thick_absorber_nan",
        )
    )

    # Grazing.
    register(
        RefCase(
            id="grazing_near",
            kind="cross_code",
            stack=_real(QUICKSTART_NAMES, QUICKSTART_THICKNESS),
            wavelengths_m=(500e-9, 600e-9, 700e-9),
            angles_rad=(math.pi / 2 - 1e-3,),
            polarization="s",
            n_layers=6,
            bug="grazing_90",
        )
    )
    register(
        RefCase(
            id="grazing_exact",
            kind="analytic",
            stack=_real(QUICKSTART_NAMES, QUICKSTART_THICKNESS),
            wavelengths_m=(500e-9, 600e-9, 700e-9),
            angles_rad=(math.pi / 2,),
            polarization="s",
            n_layers=6,
            bug="grazing_90",
        )
    )

    # FIX-02: float32(pi/2) is slightly beyond 90 deg, where Byrnes refuses the
    # angle. The physically equivalent forward angle is pi - float64(float32(pi/2)).
    _grazing_f32_angle = math.pi - float(np.float32(math.pi / 2.0))
    for pol in ("s", "p"):
        register(
            RefCase(
                id=f"grazing_f32_{pol}",
                kind="analytic",
                stack=_real(QUICKSTART_NAMES, QUICKSTART_THICKNESS),
                wavelengths_m=(500e-9, 600e-9, 700e-9),
                angles_rad=(_grazing_f32_angle,),
                polarization=pol,
                n_layers=6,
            )
        )

    # Total internal reflection.
    for pol in ("s", "p"):
        register(
            RefCase(
                id=f"tir_{pol}",
                kind="analytic",
                stack=_syn(["glass", "glass", "air"], [100e-9]),
                wavelengths_m=(LAMBDA_0,),
                angles_rad=(deg(60),),
                polarization=pol,
                n_layers=1,
                bug="tir_exit",
            )
        )

    # Scalar-polarization NaN.
    register(
        RefCase(
            id="scalar_pol",
            kind="analytic",
            stack=_real(["Air", "TiO2", "SiO2"], [100e-9]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
            bug="scalar_pol_nan",
        )
    )

    # Back-side outputs: registered but skipped until CORE-07.
    register(
        RefCase(
            id="core07_reciprocity",
            kind="analytic",
            stack=_real(["Air", "TiO2", "SiO2"], [100e-9]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0, deg(30)),
            polarization="s",
            n_layers=1,
            requires="CORE-07",
        )
    )

    # Cross-code references (frozen Byrnes 0.2.0, float64).
    cross_wavelengths = (500e-9, 550e-9, 600e-9, 650e-9, 700e-9)
    cross_angles = tuple(deg(a) for a in (0, 30, 60, 70))
    for pol in ("s", "p"):
        register(
            RefCase(
                id=f"cross_readme_{pol}",
                kind="cross_code",
                stack=_real(QUICKSTART_NAMES, QUICKSTART_THICKNESS),
                wavelengths_m=cross_wavelengths,
                angles_rad=cross_angles,
                polarization=pol,
                n_layers=6,
            )
        )
        register(
            RefCase(
                id=f"cross_readme_incoh_{pol}",
                kind="cross_code",
                stack=_real(QUICKSTART_NAMES, INCOH_THICKNESS, INCOH_COHERENCY),
                wavelengths_m=cross_wavelengths,
                angles_rad=cross_angles,
                polarization=pol,
                n_layers=6,
            )
        )

    register(
        RefCase(
            id="cross_issue44_merged",
            kind="cross_code",
            stack=_real(["Air", "SiO2", "Air"], [100e-9]),
            wavelengths_m=tuple(400e-9 + index * 100e-9 for index in range(5)),
            angles_rad=(deg(45),),
            polarization="s",
            n_layers=1,
        )
    )
    register(
        RefCase(
            id="cross_issue44_unmerged",
            kind="cross_code",
            stack=_real(
                ["Air", "Air", "Air", "Air", "SiO2", "Air"],
                [50e-9, 100e-9, 150e-9, 100e-9],
            ),
            wavelengths_m=tuple(400e-9 + index * 100e-9 for index in range(5)),
            angles_rad=(deg(45),),
            polarization="s",
            n_layers=4,
        )
    )

    for layers in (1, 6, 20, 200):
        names, thickness = _qw_stack(layers)
        register(
            RefCase(
                id=f"cross_qw_n{layers}",
                kind="cross_code",
                stack=_real(names, thickness),
                wavelengths_m=(LAMBDA_0,),
                angles_rad=tuple(deg(a) for a in (0, 30, 60)),
                polarization="s",
                n_layers=layers,
            )
        )

    register(
        RefCase(
            id="cross_ito",
            kind="cross_code",
            stack=_real(["Air", "ITO", "SiO2"], [150e-9]),
            wavelengths_m=(450e-9, 550e-9, 650e-9),
            angles_rad=(0.0, deg(30)),
            polarization="s",
            n_layers=1,
        )
    )
    register(
        RefCase(
            id="cross_ge",
            kind="cross_code",
            stack=_real(["Air", "Ge", "SiO2"], [100e-9]),
            wavelengths_m=(550e-9, 700e-9, 900e-9),
            angles_rad=(0.0, deg(30)),
            polarization="s",
            n_layers=1,
        )
    )

    # x64 crash: a simple coherent stack, checked only in the x64 job.
    register(
        RefCase(
            id="cross_x64_crash",
            kind="cross_code",
            stack=_real(["Air", "TiO2", "SiO2"], [100e-9]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0,),
            polarization="s",
            n_layers=1,
            bug="x64_crash",
        )
    )

    # FIX-02: Byrnes TIR grid. Three lossless-incidence stacks, one >= 5 layers,
    # all with a lossless exit, 0-89 deg away from theta_c.
    tir_angles = tuple(deg(a) for a in (0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 89))
    _tir_stacks = {
        "tio2": (["TiO2", "SiO2", "Air"], [200e-9]),
        "multilayer": (
            ["TiO2", "SiO2", "Y2O3", "SiO2", "TiO2", "Y2O3", "Air"],
            [100e-9, 200e-9, 150e-9, 250e-9, 120e-9],
        ),
        "caf2": (["CaF2", "SiO2", "Air"], [200e-9]),
    }
    for label, (names, thickness) in _tir_stacks.items():
        for polarization in ("s", "p"):
            register(
                RefCase(
                    id=f"tir_grid_{label}_{polarization}",
                    kind="cross_code",
                    stack=_real(names, thickness),
                    wavelengths_m=(500e-9, 550e-9, 600e-9),
                    angles_rad=tir_angles,
                    polarization=polarization,
                    n_layers=len(thickness),
                )
            )

    # FIX-02: SPR, owner-approved constants, 40-89 deg (theta_c ~ 61.5 deg).
    register(
        RefCase(
            id="spr_au_water",
            kind="cross_code",
            stack=_syn(["spr_glass", "au_spr", "water"], [45e-9]),
            wavelengths_m=(633e-9,),
            angles_rad=tuple(deg(a) for a in range(40, 90)),
            polarization="p",
            n_layers=1,
        )
    )
    register(
        RefCase(
            id="spr_au_water_s",
            kind="cross_code",
            stack=_syn(["spr_glass", "au_spr", "water"], [45e-9]),
            wavelengths_m=(633e-9,),
            angles_rad=tuple(deg(a) for a in range(40, 90)),
            polarization="s",
            n_layers=1,
        )
    )

    # FIX-02: Byrnes tmm 0.2.0 examples.sample6 (prism | Cr 5 nm | Au 30 nm | air,
    # 633 nm, 30-60 deg over 300 points, p), constants and grid from the source.
    register(
        RefCase(
            id="sample6",
            kind="cross_code",
            stack=_syn(["s6_prism", "s6_cr", "s6_au", "s6_air"], [5e-9, 30e-9]),
            wavelengths_m=(633e-9,),
            angles_rad=tuple(deg(30.0) + i * (deg(60.0) - deg(30.0)) / 299.0 for i in range(300)),
            polarization="p",
            n_layers=2,
        )
    )

    # FIX-02: gain substrate (passive-only rule would give the wrong numbers).
    register(
        RefCase(
            id="gain_exit",
            kind="analytic",
            stack=_syn(["air", "gain_sio2", "gain_exit"], [100e-9]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(0.0, deg(30)),
            polarization="s",
            n_layers=1,
        )
    )

    # FIX-02: incoherent TIR path also uses the fixed angles.
    register(
        RefCase(
            id="incoh_tir",
            kind="cross_code",
            stack=_real(["TiO2", "SiO2", "Air"], [200e-9], [True]),
            wavelengths_m=(LAMBDA_0,),
            angles_rad=(deg(60),),
            polarization="s",
            n_layers=1,
        )
    )


_define()
