"""Data advisories for the bundled material tables (MAT-02).

The flags and the docs page must agree, and every number printed in the docs
page must come from the loaded tables.  The worked example is checked against
Byrnes ``tmm`` 0.2.0 in float64 with the same ``n`` and ``k``.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np
import tmm

import tmmax
from tmmax.data import load_nk_data_numpy
from tmmax.materials.validate import load_provenance

DOC = Path(__file__).resolve().parents[1] / "docs" / "source" / "user_guide" / "data_limits.rst"
LIBRARY = Path(tmmax.__file__).resolve().parent / "nk_data" / "numpy"

#: The four names frozen by MAT-02 (guide section 5.2).
ADVISORY_FLAGS = {
    "k_overestimated_visible",
    "ir_only",
    "ends_before_1550nm",
    "fuv_oriented_table",
}

#: Names MAT-01 already used in the same ``flags`` list.  MAT-02 adds none of
#: these; they stay so the MAT-01 records and tests keep their meaning.
MAT01_FLAGS = {
    "narrow_range",
    "ir_only",
    "extended_beyond_source",
    "k_negative_noise",
}

MATERIALS = ["SiO2", "Ta2O5", "MgF2", "LaF3", "CeF3", "ZnS", "Si"]
KISCHKAT = sorted(path.stem for path in LIBRARY.glob("Kischkat_*.npy"))

EXPECTED_ADVISORY_FLAGS = {
    "SiO2": {"k_overestimated_visible", "ends_before_1550nm"},
    "Ta2O5": {"k_overestimated_visible", "ends_before_1550nm"},
    "MgF2": {"fuv_oriented_table"},
    "LaF3": {"fuv_oriented_table"},
    "CeF3": {"fuv_oriented_table", "k_overestimated_visible"},
    "ZnS": {"k_overestimated_visible"},
    "Si": {"ir_only"},
    **{name: {"ir_only"} for name in KISCHKAT},
}

#: The six dielectrics the k_overestimated_visible rule ranges over.
K_RULE_MATERIALS = ["SiO2", "Ta2O5", "MgF2", "LaF3", "CeF3", "ZnS"]


def _table(name):
    return np.asarray(load_nk_data_numpy(name))


def _n_k(name, wavelength_um):
    table = _table(name)
    wavelength = table[0]
    if wavelength_um < wavelength.min() or wavelength_um > wavelength.max():
        return None
    return (
        float(np.interp(wavelength_um, wavelength, table[1])),
        float(np.interp(wavelength_um, wavelength, table[2])),
    )


def _advisory_flags(record):
    """The MAT-02 advisory flags of one provenance record (MAT-01 names removed)."""
    return set(record["flags"]) & ADVISORY_FLAGS


def _doc_rows():
    """Rows of the docs csv-table.

    Columns: material, range, flags, problem, k(0.55), k(1.064), advice.
    """
    rows = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith('"'):
            continue
        row = next(csv.reader([stripped], skipinitialspace=True))
        if len(row) == 7 and row[0] in set(MATERIALS + KISCHKAT):
            rows.append(row)
    return rows


def test_flags_are_the_frozen_names():
    records = load_provenance()
    used = {flag for record in records.values() for flag in record["flags"]}
    assert used <= ADVISORY_FLAGS | MAT01_FLAGS
    assert ADVISORY_FLAGS <= used


def test_each_listed_material_carries_its_flag():
    records = load_provenance()
    for name, expected in EXPECTED_ADVISORY_FLAGS.items():
        flags = set(records[name]["flags"])
        assert expected <= flags, (name, expected, flags)

    # The "(confirm)" rule: fuv_oriented_table only when the measured table
    # starts at or below 0.05 um.  ZnS starts at 0.2214 um, so it is not set.
    assert _table("ZnS")[0].min() > 0.05
    assert "fuv_oriented_table" not in records["ZnS"]["flags"]
    for name, record in records.items():
        if "fuv_oriented_table" in record["flags"]:
            assert _table(name)[0].min() <= 0.05, name


def test_k_overestimated_visible_follows_the_measured_sio2_k():
    """k_overestimated_visible iff k(0.55 um) >= SiO2's k(0.55 um), both measured."""
    records = load_provenance()
    sio2_k = _n_k("SiO2", 0.55)[1]
    for name in K_RULE_MATERIALS:
        k = _n_k(name, 0.55)[1]
        carries = "k_overestimated_visible" in records[name]["flags"]
        assert carries == (k >= sio2_k), (name, k, sio2_k, carries)
    assert {n for n in K_RULE_MATERIALS if "k_overestimated_visible" in records[n]["flags"]} == {"SiO2", "Ta2O5", "CeF3", "ZnS"}


def test_flagged_ranges_agree_with_the_loaded_tables():
    records = load_provenance()
    for name in ("SiO2", "Ta2O5"):
        assert _table(name)[0].max() < 1.55, name
        assert "ends_before_1550nm" in records[name]["flags"], name
    for name in ("Si",):
        assert _table(name)[0].min() >= 2.0, name
        assert "ir_only" in records[name]["flags"], name
    for name in KISCHKAT:
        wavelength = _table(name)[0]
        assert wavelength.max() < 0.4 or wavelength.min() > 0.7, name
        assert "ir_only" in records[name]["flags"], name


def test_docs_page_names_every_flag_and_material():
    text = DOC.read_text(encoding="utf-8")
    for flag in ADVISORY_FLAGS:
        assert flag in text, flag
    for name in MATERIALS + KISCHKAT:
        assert name in text, name


def test_docs_table_numbers_come_from_the_loaded_tables():
    rows = _doc_rows()
    assert {row[0] for row in rows} == set(MATERIALS + KISCHKAT)
    by_name = {row[0]: row for row in rows}
    records = load_provenance()

    for name, row in by_name.items():
        table = _table(name)
        lo, hi = float(table[0].min()), float(table[0].max())
        assert row[1] == f"{lo:.6f}-{hi:.6f}", name

        printed = set() if row[2] == "none" else set(row[2].split(", "))
        assert printed == _advisory_flags(records[name]), (name, row[2])

        for column, wavelength in ((4, 0.55), (5, 1.064)):
            measured = _n_k(name, wavelength)
            if measured is None:
                assert row[column] == "out of table", (name, column)
            else:
                assert float(row[column]) == float(f"{measured[1]:.6e}"), (name, column)


def test_worked_example_matches_byrnes():
    # WORKED-EXAMPLE-START
    import numpy as np

    import tmmax.compat.tmm as ct
    from tmmax.data import load_nk_data_numpy

    table = np.asarray(load_nk_data_numpy("SiO2"))
    n = float(np.interp(0.55, table[0], table[1]))
    k = float(np.interp(0.55, table[0], table[2]))

    result = ct.coh_tmm("s", [1.0, complex(n, k), 1.0], [np.inf, 5e-6, np.inf], 0.0, 550e-9)
    A = 1.0 - result["R"] - result["T"]
    # WORKED-EXAMPLE-END

    reference = tmm.coh_tmm("s", [1.0, complex(n, k), 1.0], [np.inf, 5e-6, np.inf], 0.0, 550e-9)
    a_reference = 1.0 - reference["R"] - reference["T"]

    import jax

    atol = 1e-6 if jax.config.read("jax_enable_x64") else 1e-4
    assert abs(A - a_reference) <= atol

    text = DOC.read_text(encoding="utf-8")
    match = re.search(r"``A = ([0-9.]+)``", text)
    assert match is not None, "the docs page must state the value as ``A = ...``"
    stated = float(match.group(1))
    assert abs(A - stated) <= 0.01 * abs(stated)

    a_rough = 1.0 - math.exp(-4.0 * math.pi * k * 5e-6 / 550e-9)
    match = re.search(r"``A_rough = ([0-9.]+)``", text)
    assert match is not None, "the docs page must state ``A_rough = ...``"
    stated_rough = float(match.group(1))
    assert abs(a_rough - stated_rough) <= 0.01 * abs(stated_rough)
