"""Pure case data for the golden-master tests.

Nothing here imports ``tmmax`` at module level, so the recorder can load this
file while a baseline checkout of tmmax sits on ``sys.path``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Frozen material lists (guide TEST-01, prompt point 2). Never scan the folder.
# ---------------------------------------------------------------------------

MATERIALS = (
    "ALON",
    "Air",
    "Al2O3",
    "CaF2",
    "CdS",
    "CdTe",
    "CeF3",
    "Ge",
    "HfO2",
    "ITO",
    "Kischkat_Al2O3",
    "Kischkat_AlN",
    "Kischkat_Si3N4",
    "Kischkat_SiO2",
    "Kischkat_TiO2",
    "LaF3",
    "LiF",
    "MgF2",
    "MgO",
    "NaF",
    "Nb2O5",
    "PbF2",
    "Sc2O3",
    "Si",
    "Si3N4",
    "SiO",
    "SiO2",
    "SrF2",
    "Ta2O5",
    "Te",
    "TiO2",
    "Y2O3",
    "ZnS",
    "ZnSe",
    "ZrO2",
)

NK_FILES = (
    "tmmax/nk_data/csv/ALON.csv",
    "tmmax/nk_data/csv/Air.csv",
    "tmmax/nk_data/csv/Al2O3.csv",
    "tmmax/nk_data/csv/CaF2.csv",
    "tmmax/nk_data/csv/CdS.csv",
    "tmmax/nk_data/csv/CdTe.csv",
    "tmmax/nk_data/csv/CeF3.csv",
    "tmmax/nk_data/csv/Ge.csv",
    "tmmax/nk_data/csv/HfO2.csv",
    "tmmax/nk_data/csv/ITO.csv",
    "tmmax/nk_data/csv/Kischkat_Al2O3.csv",
    "tmmax/nk_data/csv/Kischkat_AlN.csv",
    "tmmax/nk_data/csv/Kischkat_Si3N4.csv",
    "tmmax/nk_data/csv/Kischkat_SiO2.csv",
    "tmmax/nk_data/csv/Kischkat_TiO2.csv",
    "tmmax/nk_data/csv/LaF3.csv",
    "tmmax/nk_data/csv/LiF.csv",
    "tmmax/nk_data/csv/MgF2.csv",
    "tmmax/nk_data/csv/MgO.csv",
    "tmmax/nk_data/csv/NaF.csv",
    "tmmax/nk_data/csv/Nb2O5.csv",
    "tmmax/nk_data/csv/PbF2.csv",
    "tmmax/nk_data/csv/Sc2O3.csv",
    "tmmax/nk_data/csv/Si.csv",
    "tmmax/nk_data/csv/Si3N4.csv",
    "tmmax/nk_data/csv/SiO.csv",
    "tmmax/nk_data/csv/SiO2.csv",
    "tmmax/nk_data/csv/SrF2.csv",
    "tmmax/nk_data/csv/Ta2O5.csv",
    "tmmax/nk_data/csv/Te.csv",
    "tmmax/nk_data/csv/TiO2.csv",
    "tmmax/nk_data/csv/Y2O3.csv",
    "tmmax/nk_data/csv/ZnS.csv",
    "tmmax/nk_data/csv/ZnSe.csv",
    "tmmax/nk_data/csv/ZrO2.csv",
    "tmmax/nk_data/numpy/ALON.npy",
    "tmmax/nk_data/numpy/Air.npy",
    "tmmax/nk_data/numpy/Al2O3.npy",
    "tmmax/nk_data/numpy/CaF2.npy",
    "tmmax/nk_data/numpy/CdS.npy",
    "tmmax/nk_data/numpy/CdTe.npy",
    "tmmax/nk_data/numpy/CeF3.npy",
    "tmmax/nk_data/numpy/Ge.npy",
    "tmmax/nk_data/numpy/HfO2.npy",
    "tmmax/nk_data/numpy/ITO.npy",
    "tmmax/nk_data/numpy/Kischkat_Al2O3.npy",
    "tmmax/nk_data/numpy/Kischkat_AlN.npy",
    "tmmax/nk_data/numpy/Kischkat_Si3N4.npy",
    "tmmax/nk_data/numpy/Kischkat_SiO2.npy",
    "tmmax/nk_data/numpy/Kischkat_TiO2.npy",
    "tmmax/nk_data/numpy/LaF3.npy",
    "tmmax/nk_data/numpy/LiF.npy",
    "tmmax/nk_data/numpy/MgF2.npy",
    "tmmax/nk_data/numpy/MgO.npy",
    "tmmax/nk_data/numpy/NaF.npy",
    "tmmax/nk_data/numpy/Nb2O5.npy",
    "tmmax/nk_data/numpy/PbF2.npy",
    "tmmax/nk_data/numpy/Sc2O3.npy",
    "tmmax/nk_data/numpy/Si.npy",
    "tmmax/nk_data/numpy/Si3N4.npy",
    "tmmax/nk_data/numpy/SiO.npy",
    "tmmax/nk_data/numpy/SiO2.npy",
    "tmmax/nk_data/numpy/SrF2.npy",
    "tmmax/nk_data/numpy/Ta2O5.npy",
    "tmmax/nk_data/numpy/Te.npy",
    "tmmax/nk_data/numpy/TiO2.npy",
    "tmmax/nk_data/numpy/Y2O3.npy",
    "tmmax/nk_data/numpy/ZnS.npy",
    "tmmax/nk_data/numpy/ZnSe.npy",
    "tmmax/nk_data/numpy/ZrO2.npy",
)

#: Every public function from guide section 4 must have at least one case.
PUBLIC_FUNCTIONS = (
    "find_coh_and_incoh_indices",
    "tmm_coh_single_wl_angle_point",
    "tmm_incoh_single_wl_angle_point",
    "tmm_coh_single_wl_angle_point_jit",
    "vectorized_coh_tmm",
    "vectorized_incoh_tmm",
    "tmm_coh",
    "tmm",
    "compute_layer_angles",
    "fresnel_s",
    "fresnel_p",
    "compute_kz",
    "compute_inc_layer_pass",
    "compute_rt",
    "coh_cascaded_matrix_multiplication",
    "incoh_cascaded_matrix_multiplication",
    "create_data",
    "create_nk_list",
    "material_distribution_to_set",
    "common_wavelength_band",
    "calculate_chromatic_dispersion",
    "get_max_absorption_wavelength",
    "generate_random_deviated_thicknesses",
    "thickness_sensitivity",
)


@dataclass(frozen=True)
class Case:
    id: str
    function: str
    runner: str
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    bug_id: str | None = None
    n_layers: int = 1
    rng: bool = False


# ---------------------------------------------------------------------------
# Shared grids and stacks
# ---------------------------------------------------------------------------

QUICKSTART_MATERIALS = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
QUICKSTART_THICKNESS = [630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9]
QUICKSTART_WAVELENGTHS = [500e-9 + i * (200e-9 / 99) for i in range(100)]
QUICKSTART_ANGLES = [i * (70 * math.pi / 180 / 9) for i in range(10)]

INCOH_MATERIALS = QUICKSTART_MATERIALS
INCOH_THICKNESS = [2000e-9, 100e-9, 2000e-9, 100e-9, 2000e-9, 100e-9]
INCOH_COHERENCY = [1, 0, 1, 0, 1, 0]

TIO2_QW = 57.2e-9
SIO2_QW = 94.2e-9


def _qw_stack(n_layers: int):
    """Alternating TiO2/SiO2 quarter-wave stack starting and ending with TiO2."""
    materials = ["Air"]
    thickness = []
    for index in range(n_layers):
        materials.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(TIO2_QW if index % 2 == 0 else SIO2_QW)
    materials.append("Air")
    return materials, thickness


def _deg(angle):
    return angle * math.pi / 180.0


def _tir_vec_stack(n_layers: int):
    """CaF2 incidence, alternating TiO2/SiO2, Air exit: TIR above ~44 deg."""
    materials = ["CaF2"]
    thickness = []
    for index in range(n_layers):
        materials.append("TiO2" if index % 2 == 0 else "SiO2")
        thickness.append(TIO2_QW if index % 2 == 0 else SIO2_QW)
    materials.append("Air")
    return materials, thickness


_G11_ANGLES = tuple(_deg(angle) for angle in range(90))
_G11_WAVELENGTHS = [500e-9, 550e-9, 600e-9]


def _g11_cases():
    """PERF-02: vectorized_coh_tmm s/p, N=6/200, 0..89 deg (TIR column)."""
    result = []
    for size in (6, 200):
        materials, thickness = _tir_vec_stack(size)
        for polarization in ("s", "p"):
            result.append(
                Case(
                    f"G11_vec_tir_n{size}_{polarization}",
                    "vectorized_coh_tmm",
                    "vectorized_coh",
                    {
                        "material_list": materials,
                        "thickness": thickness,
                        "wavelengths": _G11_WAVELENGTHS,
                        "angles": _G11_ANGLES,
                        "polarization": polarization,
                    },
                    status="known_bug",
                    bug_id="tir_exit",
                    n_layers=size,
                )
            )
    return tuple(result)


_G11_CASES = _g11_cases()


_QW_200_MATERIALS, _QW_200_THICKNESS = _qw_stack(200)
_QW_20_MATERIALS, _QW_20_THICKNESS = _qw_stack(20)
_QW_6_MATERIALS, _QW_6_THICKNESS = _qw_stack(6)


def _hl_200_h_stack():
    """(HL)^200 H: 200 TiO2/SiO2 pairs followed by one more TiO2 layer."""
    materials = ["Air"]
    thickness = []
    for _ in range(200):
        materials.extend(["TiO2", "SiO2"])
        thickness.extend([TIO2_QW, SIO2_QW])
    materials.extend(["TiO2", "Air"])
    thickness.append(TIO2_QW)
    return materials, thickness


_HL_200_H_MATERIALS, _HL_200_H_THICKNESS = _hl_200_h_stack()


# ---------------------------------------------------------------------------
# PERF-01: frozen create_data subsets (guide step 1)
#
# The lists below are literals on purpose: no folder scan and no ``random``
# module at runtime, so a data file added later can never change this case.
# They were produced once, offline, with a 31-bit LCG (a = 1103515245,
# c = 12345, m = 2**31; seed = 1903 + i) and a Fisher-Yates shuffle of
# ``MATERIALS``; the sizes cycle 1, 2, ..., 7.  ITO appears in six subsets,
# ``subset_19`` repeats ``TiO2``, and ``all`` is the sorted 35-name list.
# ---------------------------------------------------------------------------

CREATE_DATA_SUBSETS = {
    "all": [
        "ALON",
        "Air",
        "Al2O3",
        "CaF2",
        "CdS",
        "CdTe",
        "CeF3",
        "Ge",
        "HfO2",
        "ITO",
        "Kischkat_Al2O3",
        "Kischkat_AlN",
        "Kischkat_Si3N4",
        "Kischkat_SiO2",
        "Kischkat_TiO2",
        "LaF3",
        "LiF",
        "MgF2",
        "MgO",
        "NaF",
        "Nb2O5",
        "PbF2",
        "Sc2O3",
        "Si",
        "Si3N4",
        "SiO",
        "SiO2",
        "SrF2",
        "Ta2O5",
        "Te",
        "TiO2",
        "Y2O3",
        "ZnS",
        "ZnSe",
        "ZrO2",
    ],
    "subset_00": ["HfO2"],
    "subset_01": ["Te", "LiF"],
    "subset_02": ["ALON", "ZnS", "CdS"],
    "subset_03": ["ITO", "Air", "CaF2", "HfO2"],
    "subset_04": ["ALON", "Al2O3", "HfO2", "Kischkat_AlN", "SiO2"],
    "subset_05": ["Air", "CeF3", "Ta2O5", "Te", "CdTe", "Ge"],
    "subset_06": [
        "CeF3",
        "Si3N4",
        "Al2O3",
        "Sc2O3",
        "LiF",
        "Ge",
        "Kischkat_Si3N4",
    ],
    "subset_07": ["SiO2"],
    "subset_08": ["LiF", "ZnS"],
    "subset_09": ["Ge", "CaF2", "Al2O3"],
    "subset_10": ["ITO", "Al2O3", "CdS", "ALON"],
    "subset_11": ["Air", "CdTe", "Kischkat_SiO2", "ZrO2", "ITO"],
    "subset_12": [
        "HfO2",
        "Kischkat_TiO2",
        "CeF3",
        "ZnS",
        "Ta2O5",
        "CdTe",
    ],
    "subset_13": [
        "NaF",
        "LaF3",
        "SiO2",
        "ITO",
        "CdTe",
        "ZnS",
        "Al2O3",
    ],
    "subset_14": ["ZnS"],
    "subset_15": ["ITO", "HfO2"],
    "subset_16": ["ITO", "SiO2", "MgO"],
    "subset_17": [
        "Kischkat_SiO2",
        "LaF3",
        "CdTe",
        "Kischkat_AlN",
    ],
    "subset_18": [
        "Al2O3",
        "HfO2",
        "Kischkat_TiO2",
        "CeF3",
        "ALON",
    ],
    "subset_19": [
        "TiO2",
        "NaF",
        "TiO2",
        "LaF3",
        "PbF2",
        "CdTe",
        "HfO2",
    ],
}


def _g5_cases():
    """Every G5 stack size through tmm, tmm_coh and vectorized_coh_tmm."""
    result = []
    sizes = (1, 6, 20, 200)
    functions = (("tmm", "tmm"), ("tmm_coh", "tmm_coh"), ("vectorized", "vectorized_coh"))
    for size in sizes:
        materials, thickness = _qw_stack(size)
        for suffix, runner in functions:
            result.append(
                Case(
                    f"G5_n{size}_{suffix}",
                    "tmm" if suffix == "tmm" else ("tmm_coh" if suffix == "tmm_coh" else "vectorized_coh_tmm"),
                    runner,
                    {
                        "material_list": materials,
                        "thickness": thickness,
                        "wavelengths": [550e-9],
                        "angles": [0.0],
                        "polarization": "s",
                    },
                    n_layers=size,
                )
            )
    return tuple(result)


_G5_CASES = _g5_cases()


CASES = (
    # G1 quickstart ---------------------------------------------------------
    Case(
        "G1_quickstart_s",
        "tmm",
        "tmm",
        {
            "material_list": QUICKSTART_MATERIALS,
            "thickness": QUICKSTART_THICKNESS,
            "wavelengths": QUICKSTART_WAVELENGTHS,
            "angles": QUICKSTART_ANGLES,
            "polarization": "s",
        },
        n_layers=6,
    ),
    Case(
        "G1_quickstart_p",
        "tmm",
        "tmm",
        {
            "material_list": QUICKSTART_MATERIALS,
            "thickness": QUICKSTART_THICKNESS,
            "wavelengths": QUICKSTART_WAVELENGTHS,
            "angles": QUICKSTART_ANGLES,
            "polarization": "p",
        },
        n_layers=6,
    ),
    # G2 README incoherent --------------------------------------------------
    Case(
        "G2_readme_incoh_s",
        "tmm",
        "tmm",
        {
            "material_list": INCOH_MATERIALS,
            "thickness": INCOH_THICKNESS,
            "wavelengths": QUICKSTART_WAVELENGTHS,
            "angles": QUICKSTART_ANGLES,
            "coherency": INCOH_COHERENCY,
            "polarization": "s",
        },
        n_layers=6,
    ),
    Case(
        "G2_readme_incoh_p",
        "tmm",
        "tmm",
        {
            "material_list": INCOH_MATERIALS,
            "thickness": INCOH_THICKNESS,
            "wavelengths": QUICKSTART_WAVELENGTHS,
            "angles": QUICKSTART_ANGLES,
            "coherency": INCOH_COHERENCY,
            "polarization": "p",
        },
        n_layers=6,
    ),
    # G3 anti-reflection ----------------------------------------------------
    Case(
        "G3_ar_0_s",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "MgF2", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [500e-9, 550e-9, 600e-9],
            "angles": [0.0],
            "polarization": "s",
        },
    ),
    Case(
        "G3_ar_0_p",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "MgF2", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [500e-9, 550e-9, 600e-9],
            "angles": [0.0],
            "polarization": "p",
        },
    ),
    Case(
        "G3_ar_60_s",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "MgF2", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [500e-9, 550e-9, 600e-9],
            "angles": [_deg(60)],
            "polarization": "s",
        },
    ),
    Case(
        "G3_ar_60_p",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "MgF2", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [500e-9, 550e-9, 600e-9],
            "angles": [_deg(60)],
            "polarization": "p",
        },
    ),
    # G4 absorbing films ----------------------------------------------------
    Case(
        "G4_absorb_ITO",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "ITO", "SiO2"],
            "thickness": [150e-9],
            "wavelengths": [450e-9, 550e-9, 650e-9],
            "angles": [0.0, _deg(30)],
            "polarization": "s",
        },
    ),
    Case(
        "G4_absorb_Ge",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "Ge", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [550e-9, 700e-9, 900e-9],
            "angles": [0.0, _deg(30)],
            "polarization": "s",
        },
    ),
    # G5 quarter-wave stacks, every n through all three coherent functions ---
    *_G5_CASES,
    # G6 issue 44 ------------------------------------------------------------
    Case(
        "G6_issue44_merged",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "SiO2", "Air"],
            "thickness": [100e-9],
            "wavelengths": [400e-9 + i * 100e-9 for i in range(5)],
            "angles": [_deg(45)],
            "polarization": "s",
        },
    ),
    Case(
        "G6_issue44_unmerged",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "Air", "Air", "Air", "SiO2", "Air"],
            "thickness": [50e-9, 100e-9, 150e-9, 100e-9],
            "wavelengths": [400e-9 + i * 100e-9 for i in range(5)],
            "angles": [_deg(45)],
            "polarization": "s",
        },
        n_layers=4,
    ),
    # G7 angles --------------------------------------------------------------
    Case(
        "G7_angles",
        "tmm",
        "tmm",
        {
            "material_list": QUICKSTART_MATERIALS,
            "thickness": QUICKSTART_THICKNESS,
            "wavelengths": [500e-9, 600e-9, 700e-9],
            "angles": [0.0, math.pi / 2 - 1e-3],
            "polarization": "s",
        },
        n_layers=6,
    ),
    Case(
        "G7_grazing",
        "tmm",
        "tmm",
        {
            "material_list": QUICKSTART_MATERIALS,
            "thickness": QUICKSTART_THICKNESS,
            "wavelengths": [500e-9, 600e-9, 700e-9],
            "angles": [math.pi / 2],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="grazing_90",
        n_layers=6,
    ),
    # G8 known bugs ----------------------------------------------------------
    Case(
        "G8_tir_s",
        "tmm",
        "tmm",
        {
            "material_list": ["CaF2", "ITO", "Air"],
            "thickness": [30e-9],
            "wavelengths": [550e-9],
            "angles": [_deg(60)],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="tir_exit",
    ),
    Case(
        "G8_tir_p",
        "tmm",
        "tmm",
        {
            "material_list": ["CaF2", "ITO", "Air"],
            "thickness": [30e-9],
            "wavelengths": [550e-9],
            "angles": [_deg(60)],
            "polarization": "p",
        },
        status="known_bug",
        bug_id="tir_exit",
    ),
    Case(
        "G8_thick_absorber_s",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "Ge", "SiO2"],
            "thickness": [50e-6],
            "wavelengths": [550e-9],
            "angles": [0.0],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="thick_absorber_nan",
    ),
    Case(
        "G8_thick_absorber_p",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "Ge", "SiO2"],
            "thickness": [50e-6],
            "wavelengths": [550e-9],
            "angles": [0.0],
            "polarization": "p",
        },
        status="known_bug",
        bug_id="thick_absorber_nan",
    ),
    Case(
        "G8_deep_stack",
        "tmm",
        "tmm",
        {
            "material_list": _HL_200_H_MATERIALS,
            "thickness": _HL_200_H_THICKNESS,
            "wavelengths": [550e-9],
            "angles": [0.0],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="deep_stack_nan",
        n_layers=401,
    ),
    Case(
        "G8_incoh_absorbing_s",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "Ge", "SiO2"],
            "thickness": [12e-9],
            "wavelengths": [550e-9],
            "angles": [0.0],
            "coherency": [1],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="incoh_absorbing",
    ),
    Case(
        "G8_incoh_absorbing_p",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "Ge", "SiO2"],
            "thickness": [12e-9],
            "wavelengths": [550e-9],
            "angles": [0.0],
            "coherency": [1],
            "polarization": "p",
        },
        status="known_bug",
        bug_id="incoh_absorbing",
    ),
    Case(
        "G8_scalar_pol",
        "vectorized_coh_tmm",
        "vectorized_coh",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [550e-9],
            "angles": [0.0],
            "polarization": "scalar_s",
        },
        status="known_bug",
        bug_id="scalar_pol_nan",
    ),
    Case(
        "G8_x64_crash",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "thickness": [100e-9],
            "wavelengths": [550e-9],
            "angles": [0.0],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="x64_crash",
    ),
    # G11 PERF-02 static twin: s/p, N=6/200, 0..89 deg including TIR ---
    *_G11_CASES,
    # G9 materials -----------------------------------------------------------
    Case(
        "G9_materials",
        "tmm",
        "materials",
        {
            "materials": list(MATERIALS),
            "thickness": 100e-9,
            "angles": [0.0],
            "polarization": "s",
        },
        n_layers=1,
    ),
    # G10 clamping -----------------------------------------------------------
    Case(
        "G10_clamp",
        "tmm",
        "tmm",
        {
            "material_list": ["Air", "SiO2", "Air"],
            "thickness": [1e-6],
            "wavelengths": [2e-6],
            "angles": [0.0],
            "polarization": "s",
        },
    ),
    # L low-level ------------------------------------------------------------
    Case(
        "L_find_coh",
        "find_coh_and_incoh_indices",
        "find_coh",
        {
            "coherency": [0, 0, 0, 1, 0, 0, 1],
        },
    ),
    Case(
        "L_layer_angles",
        "compute_layer_angles",
        "layer_angles",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "wavelength": 550e-9,
            "angle": _deg(30),
            "polarization": "s",
        },
    ),
    Case(
        "L_fresnel_s",
        "fresnel_s",
        "fresnel_s",
        {
            "n1": 1.0,
            "n2": 1.5,
            "theta1": 0.3,
            "theta2": 0.197,
        },
    ),
    Case(
        "L_fresnel_p",
        "fresnel_p",
        "fresnel_p",
        {
            "n1": 1.0,
            "n2": 1.5,
            "theta1": 0.3,
            "theta2": 0.197,
        },
    ),
    Case(
        "L_compute_kz",
        "compute_kz",
        "compute_kz",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "wavelength": 550e-9,
            "angle": _deg(30),
            "polarization": "s",
        },
    ),
    Case(
        "L_inc_layer_pass",
        "compute_inc_layer_pass",
        "inc_layer_pass",
        {
            "indices": [1, 2],
            "phases_real": [0.1, 0.7, 1.2],
            "phases_imag": [0.0, 0.05, 0.3],
        },
    ),
    Case(
        "L_compute_rt",
        "compute_rt",
        "compute_rt",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "wavelength": 550e-9,
            "angle": _deg(30),
            "polarization": "s",
        },
    ),
    Case(
        "L_coh_matmul",
        "coh_cascaded_matrix_multiplication",
        "coh_matmul",
        {
            "phases_real": [0.1, 0.5, 0.9],
            "phases_imag": [0.0, 0.01, 0.02],
            "r_real": [0.1, -0.2, 0.3],
            "t_real": [0.9, 0.8, 0.7],
        },
    ),
    Case(
        "L_incoh_matmul",
        "incoh_cascaded_matrix_multiplication",
        "incoh_matmul",
        {
            "forward_r": [0.1, 0.2],
            "forward_t": [0.9, 0.8],
            "backward_r": [0.15, 0.25],
            "backward_t": [0.85, 0.75],
            "layer_passes": [1.0, 0.5],
        },
    ),
    Case(
        "L_create_data",
        "create_data",
        "create_data",
        {
            "materials": ["TiO2", "SiO2"],
        },
    ),
    Case(
        "L_create_data_subsets",
        "create_data",
        "create_data_subsets",
        {
            "subsets": CREATE_DATA_SUBSETS,
        },
    ),
    Case(
        "L_create_nk_list",
        "create_nk_list",
        "create_nk_list",
        {
            "materials": ["TiO2", "SiO2"],
            "distribution": [0, 1, 0],
            "wavelength": 550e-9,
        },
    ),
    Case(
        "L_material_distribution_to_set",
        "material_distribution_to_set",
        "material_distribution_to_set",
        {
            "material_list": ["SiO2", "TiO2", "Al2O3", "TiO2", "Al2O3", "SiO2"],
        },
    ),
    Case(
        "L_common_wavelength_band",
        "common_wavelength_band",
        "common_wavelength_band",
        {
            "materials": ["TiO2", "SiO2", "MgF2"],
        },
    ),
    Case("L_chromatic_dispersion", "calculate_chromatic_dispersion", "chromatic_dispersion", {"material": "SiO2"}),
    Case("L_max_absorption", "get_max_absorption_wavelength", "max_absorption", {"material": "Ge"}),
    Case(
        "L_gen_random",
        "generate_random_deviated_thicknesses",
        "gen_random",
        {
            "thicknesses": [100e-9, 200e-9],
            "deviations": [2.0, 3.0],
            "n": 5,
        },
        rng=True,
    ),
    Case(
        "L_thickness_sensitivity",
        "thickness_sensitivity",
        "thickness_sensitivity",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "thickness": [100e-9],
            "deviations": [2.0],
            "wavelengths": [550e-9, 600e-9],
            "angles": [0.0],
            "polarization": "s",
            "n": 5,
            "seed": 1903,
        },
        rng=True,
    ),
    # MFG-01: thickness_sensitivity with pinned samples (no PRNG draw). The
    # SAMPLES below are hand-written literals, not PRNG draws and not output of
    # the code under test: row 0 is the nominal stack, every other row is within
    # +/- deviations percent of the nominal thickness layer by layer. The runner
    # patches the sampler inside tmmax.analysis, so the case is deterministic
    # and independent of the JAX PRNG flags.
    Case(
        "thickness_sensitivity_coherent_s",
        "thickness_sensitivity",
        "thickness_sensitivity_pinned",
        {
            "material_list": ["Air", "TiO2", "SiO2", "TiO2", "SiO2", "TiO2", "SiO2", "Air"],
            "thickness": [100e-9, 200e-9, 150e-9, 250e-9, 120e-9, 180e-9],
            "deviations": [2.0, 3.0, 4.0, 2.0, 5.0, 3.0],
            "samples": [
                [100e-9, 200e-9, 150e-9, 250e-9, 120e-9, 180e-9],
                [101.2e-9, 197.0e-9, 153.0e-9, 248.75e-9, 117.6e-9, 182.7e-9],
                [99.0e-9, 203.5e-9, 147.0e-9, 251.25e-9, 123.5e-9, 178.2e-9],
                [100.8e-9, 205.0e-9, 151.5e-9, 247.5e-9, 119.0e-9, 184.5e-9],
                [98.5e-9, 196.5e-9, 155.0e-9, 252.5e-9, 121.5e-9, 176.4e-9],
                [101.6e-9, 201.0e-9, 146.0e-9, 249.5e-9, 125.0e-9, 181.5e-9],
                [99.4e-9, 198.5e-9, 149.0e-9, 253.75e-9, 115.2e-9, 179.1e-9],
                [100.4e-9, 204.0e-9, 152.5e-9, 246.25e-9, 122.4e-9, 183.6e-9],
            ],
            "wavelengths": [500e-9, 550e-9, 600e-9],
            "angles": [0.0, _deg(30)],
            "polarization": "s",
            "n": 8,
            "seed": 1903,
        },
        n_layers=6,
    ),
    Case(
        "thickness_sensitivity_coherent_p",
        "thickness_sensitivity",
        "thickness_sensitivity_pinned",
        {
            "material_list": ["Air", "TiO2", "SiO2", "TiO2", "SiO2", "TiO2", "SiO2", "Air"],
            "thickness": [100e-9, 200e-9, 150e-9, 250e-9, 120e-9, 180e-9],
            "deviations": [2.0, 3.0, 4.0, 2.0, 5.0, 3.0],
            "samples": [
                [100e-9, 200e-9, 150e-9, 250e-9, 120e-9, 180e-9],
                [101.2e-9, 197.0e-9, 153.0e-9, 248.75e-9, 117.6e-9, 182.7e-9],
                [99.0e-9, 203.5e-9, 147.0e-9, 251.25e-9, 123.5e-9, 178.2e-9],
                [100.8e-9, 205.0e-9, 151.5e-9, 247.5e-9, 119.0e-9, 184.5e-9],
                [98.5e-9, 196.5e-9, 155.0e-9, 252.5e-9, 121.5e-9, 176.4e-9],
                [101.6e-9, 201.0e-9, 146.0e-9, 249.5e-9, 125.0e-9, 181.5e-9],
                [99.4e-9, 198.5e-9, 149.0e-9, 253.75e-9, 115.2e-9, 179.1e-9],
                [100.4e-9, 204.0e-9, 152.5e-9, 246.25e-9, 122.4e-9, 183.6e-9],
            ],
            "wavelengths": [500e-9, 550e-9, 600e-9],
            "angles": [0.0, _deg(30)],
            "polarization": "p",
            "n": 8,
            "seed": 1903,
        },
        n_layers=6,
    ),
    Case(
        "L_single_coh",
        "tmm_coh_single_wl_angle_point",
        "single_coh",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "thickness": [100e-9],
            "wavelength": 550e-9,
            "angle": _deg(30),
            "polarization": "s",
        },
    ),
    Case(
        "L_single_coh_jit",
        "tmm_coh_single_wl_angle_point_jit",
        "single_coh_jit",
        {
            "material_list": ["Air", "TiO2", "SiO2"],
            "thickness": [100e-9],
            "wavelength": 550e-9,
            "angle": _deg(30),
            "polarization": "s",
        },
    ),
    Case(
        "L_single_incoh",
        "tmm_incoh_single_wl_angle_point",
        "single_incoh",
        {
            "material_list": ["Air", "TiO2", "Ge", "SiO2"],
            "thickness": [100e-9, 12e-9],
            "coherency": [0, 1],
            "wavelength": 550e-9,
            "angle": 0.0,
            "polarization": "s",
        },
        status="known_bug",
        bug_id="incoh_absorbing",
        n_layers=2,
    ),
    Case(
        "L_vectorized_incoh",
        "vectorized_incoh_tmm",
        "vectorized_incoh",
        {
            "material_list": ["Air", "TiO2", "Ge", "SiO2"],
            "thickness": [100e-9, 12e-9],
            "coherency": [0, 1],
            "wavelengths": [550e-9, 600e-9],
            "angles": [0.0, _deg(30)],
            "polarization": "s",
        },
        status="known_bug",
        bug_id="incoh_absorbing",
        n_layers=2,
    ),
)


CASES_BY_ID = {case.id: case for case in CASES}


def select(only=None):
    if only is None:
        return list(CASES)
    wanted = set(only)
    missing = wanted - set(CASES_BY_ID)
    if missing:
        raise KeyError(f"unknown case ids: {sorted(missing)}")
    return [case for case in CASES if case.id in wanted]
