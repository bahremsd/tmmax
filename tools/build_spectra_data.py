"""Build ``tmmax/spectra/data/astm_g173_03.{npy,csv}`` from pvlib's copy of the NREL/NLR table.

Maintainer script, not shipped and not run in CI. Usage::

    pip download pvlib --no-deps && unzip pvlib-*.whl pvlib/data/ASTMG173.csv
    python tools/build_spectra_data.py pvlib/data/ASTMG173.csv
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tmmax" / "spectra" / "data"

if __name__ == "__main__":
    source = Path(sys.argv[1])
    table = np.loadtxt(source, delimiter=",", skiprows=2)
    assert table.shape == (2002, 4) and np.all(np.diff(table[:, 0]) > 0)
    np.save(OUT / "astm_g173_03.npy", table)
    header = "wavelength_nm,extraterrestrial,global_tilt,direct_circumsolar"
    np.savetxt(OUT / "astm_g173_03.csv", table, delimiter=",", header=header, comments="", fmt="%.6g")
    print("source sha256", hashlib.sha256(source.read_bytes()).hexdigest())
    print("totals W/m2", np.trapezoid(table[:, 1:], table[:, 0], axis=0))
