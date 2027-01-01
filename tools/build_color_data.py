"""Build the CIE tables in ``tmmax/color/data`` from the ``colour-science`` package (BSD-3-Clause).

Maintainer script, not shipped and not run in CI::

    pip install colour-science && python tools/build_color_data.py
"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import colour
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tmmax" / "color" / "data"
PUBLICATION = {
    "cie_1931_2deg_cmf_1nm": "CIE 1931 standard observer, 2 degrees (CIE 018:2019)",
    "cie_1964_10deg_cmf_1nm": "CIE 1964 standard observer, 10 degrees (CIE 018:2019)",
    "cie_illuminants_5nm": "CIE 15:2018 tables",
    "cie_fluorescent_5nm": "CIE 15:2018 tables",
    "cie_daylight_basis_5nm": "CIE 15:2018 tables",
    "cie_scotopic_1nm": "CIE 1951 V'(lambda)",
    "cie_test_colours_5nm": "CIE 13.3:1995 test colour samples 1 to 14",
    "cie_2015_2deg_cmf_1nm": "CIE 170-2:2015, 2 degree cone-fundamental-based functions",
}


def aligned(sds, step=None):
    """``(wavelength_nm, columns)`` of several spectral distributions on their common grid."""
    wl = sds[0].wavelengths
    assert all(np.array_equal(sd.wavelengths, wl) for sd in sds)
    return wl, np.stack([sd.values for sd in sds], 1)


def write(name, wl, values, columns):
    path = OUT / f"{name}.csv"
    rows = [",".join(["wavelength_nm", *columns])]
    rows += [",".join([repr(float(w)).removesuffix(".0"), *(repr(float(v)) for v in row)]) for w, row in zip(wl, values)]
    path.write_bytes(("\n".join(rows) + "\n").encode())
    return {
        "columns": ["wavelength_nm", *columns],
        "range_nm": [float(wl[0]), float(wl[-1])],
        "step_nm": float(wl[1] - wl[0]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "publication": PUBLICATION[name],
        "source": f"colour-science {version('colour-science')} (BSD-3-Clause)",
        "builder": "tools/build_color_data.py",
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    prov = {}
    for key, name in (
        ("CIE 1931 2 Degree Standard Observer", "cie_1931_2deg_cmf_1nm"),
        ("CIE 1964 10 Degree Standard Observer", "cie_1964_10deg_cmf_1nm"),
        ("CIE 2015 2 Degree Standard Observer", "cie_2015_2deg_cmf_1nm"),
    ):
        cmf = colour.MSDS_CMFS[key]
        prov[name] = write(name, cmf.wavelengths, cmf.values, ["xbar", "ybar", "zbar"])
    names = ["A", "C", "D50", "D55", "D65", "D75"]
    prov["cie_illuminants_5nm"] = write("cie_illuminants_5nm", *aligned([colour.SDS_ILLUMINANTS[n] for n in names]), names)
    names = [f"FL{i}" for i in range(1, 13)]
    prov["cie_fluorescent_5nm"] = write("cie_fluorescent_5nm", *aligned([colour.SDS_ILLUMINANTS[n] for n in names]), names)
    from colour.colorimetry import SDS_BASIS_FUNCTIONS_CIE_ILLUMINANT_D_SERIES as BASIS

    prov["cie_daylight_basis_5nm"] = write("cie_daylight_basis_5nm", *aligned([BASIS[n] for n in ("S0", "S1", "S2")]), ["S0", "S1", "S2"])
    v = colour.colorimetry.SDS_LEFS["CIE 1951 Scotopic Standard Observer"]
    prov["cie_scotopic_1nm"] = write("cie_scotopic_1nm", v.wavelengths, v.values[:, None], ["V_prime"])
    from colour.quality.datasets import SDS_TCS

    tcs = [SDS_TCS["CIE 1995"][f"TCS{i:02d}"] for i in range(1, 15)]
    prov["cie_test_colours_5nm"] = write("cie_test_colours_5nm", *aligned(tcs), [f"TCS{i:02d}" for i in range(1, 15)])
    (OUT / "provenance.json").write_bytes((json.dumps(prov, indent=1, sort_keys=True) + "\n").encode())
