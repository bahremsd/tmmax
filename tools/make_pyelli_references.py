"""Frozen pyElli numbers for the ellipsometry tests (dev only; CI never runs it).

python -m venv venv_elli && venv_elli/bin/pip install pyElli && venv_elli/bin/python tools/make_pyelli_references.py
"""

import json
from importlib.metadata import version
from pathlib import Path

import elli
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests" / "ellipsometry" / "data" / "pyelli_refs.json"
CASES = {
    "sio2_si": ([1.0, 1.457, 3.882 + 0.019j], [50e-9]),
    "sio2_si_300": ([1.0, 1.457, 3.882 + 0.019j], [300e-9]),
    "three_layers": ([1.0, 2.1 + 0.02j, 1.46, 3.0 + 0.5j, 1.52], [80e-9, 120e-9, 30e-9]),
}
WL, ANGLES = [500e-9, 633e-9], [0.0, 45.0, 56.0, 70.0]


def iso(n):
    return elli.IsotropicMaterial(elli.ConstantRefractiveIndex(n))


refs = {}
for name, (nk, d) in CASES.items():
    layers = [elli.Layer(iso(n), x * 1e9) for n, x in zip(nk[1:-1], d)]
    stack = elli.Structure(iso(nk[0]), layers, iso(nk[-1]))
    out = {k: [] for k in ("psi", "delta", "rho_re", "rho_im", "mueller", "R", "T")}
    for angle in ANGLES:
        r = stack.evaluate(np.array(WL) * 1e9, angle)
        out["psi"].append(np.asarray(r.psi).tolist())
        out["delta"].append(np.asarray(r.delta).tolist())
        out["rho_re"].append(np.real(r.rho).tolist())
        out["rho_im"].append(np.imag(r.rho).tolist())
        out["mueller"].append(np.real(r.mueller_matrix).tolist())
        out["R"].append(np.real(r.R).tolist())
        out["T"].append(np.real(r.T).tolist())
    refs[name] = {"nk_re": np.real(nk).tolist(), "nk_im": np.imag(nk).tolist(), "d": d, **out}
OUT.write_text(json.dumps({"pyElli": version("pyElli"), "wavelength_m": WL, "angle_deg": ANGLES, "cases": refs}, indent=1))
