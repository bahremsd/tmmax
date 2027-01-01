"""Specialist modules against other programs (frozen numbers, see make_refs.py)."""

import hashlib
import json
import pathlib

import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.experimental import aniso, xrr

DATA = pathlib.Path(__file__).parent / "data"


def load(name):
    with np.load(DATA / f"{name}.npz") as f:
        arrays = {k: f[k] for k in f.files}
    about = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    assert about["sha256_arrays"] == hashlib.sha256(b"".join(np.ascontiguousarray(arrays[k]).tobytes() for k in sorted(arrays))).hexdigest()
    return arrays


def turned(index, axis, angle):
    """Rotation about any axis by Rodrigues' formula."""
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return R @ np.diag(index**2) @ R.T


@pytest.mark.parametrize("case", range(5))
def test_pymoosh_anisotropic(x64, case):
    a = load("aniso_pymoosh")
    eps = np.array([turned(*x) for x in zip(a["index"][case], a["axis"][case], a["angle"][case])])
    out = aniso.aniso_rt(eps, a["thickness_nm"][case] * 1e-9, 1.0, 1.0, [float(a["wavelength_nm"]) * 1e-9], a["theta"])
    R = np.asarray(out.R[:, 0])  # [out, in] in (s, p); r_ps of PyMoosh: p goes out, s comes in
    np.testing.assert_allclose(np.stack([R[:, 1, 1], R[:, 1, 0], R[:, 0, 1], R[:, 0, 0]], -1), a["R_pp_ps_sp_ss"][case], atol=1e-10)


@pytest.mark.parametrize("case", range(6))
def test_refnx(x64, case):
    a = load("xrr_refnx")
    rows = a["layers"][case, : a["n_layers"][case] + 2]
    sld = (rows[:, 1] + 1j * rows[:, 2]) * 1e-6
    R = xrr.reflectivity(a["q"], jnp.asarray(sld), rows[1:-1, 0], rows[1:, 3])
    np.testing.assert_allclose(R, a["R"][case], rtol=1e-9)
