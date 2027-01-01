"""Write the frozen cross-code references of the specialist modules. For developers; no test imports this file.

    pip install PyMoosh==4.0.1 refnx==0.1.68 numpy
    python tests/advanced/make_refs.py

PyMoosh is MIT, refnx is BSD-3-Clause. Only numbers are stored.
"""

import hashlib
import json
import pathlib
import platform
from importlib.metadata import version

import numpy as np

OUT = pathlib.Path(__file__).parent / "data"


def anisotropic():
    """Five free-standing stacks of two or three tilted crystals: powers of both incident polarizations at two angles.

    Both outer media are vacuum: PyMoosh 4.0.1 takes ``n sin(theta)`` of the exit medium for its waves, which is right only for equal outer media.
    """
    from PyMoosh.anisotropic import AniMaterial, AniStructure, coefficients_ani

    rng = np.random.default_rng(20261231)
    cases, powers = [], []
    for k in range(5):
        n_layers = 2 + k % 2
        index = rng.uniform(1.4, 2.4, (n_layers, 3))
        axis = rng.normal(size=(n_layers, 3))
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        angle, d = rng.uniform(0.2, 2.5, n_layers), rng.uniform(50, 400, n_layers)
        media = [1.0, *(AniMaterial(list(n**2), specialType="ANI", verbose=False) for n in index), 1.0]
        s = AniStructure(media, list(range(n_layers + 2)), [0, *d, 0], [0, *angle, 0], ["z", *axis, "z"], verbose=False)
        pad = lambda x, fill=0.0: np.concatenate([x, np.full((3 - n_layers, *x.shape[1:]), fill)])
        cases.append((pad(index, 1.0), pad(axis, 1.0), pad(angle), pad(d)))
        powers.append([[np.abs(np.array(coefficients_ani(s, 600.0, t))[4:]) ** 2 for t in (0.3, 0.9)]])
    index, axis, angle, d = (np.array(x) for x in zip(*cases))
    return {
        "index": index,
        "axis": axis,
        "angle": angle,
        "thickness_nm": d,
        "theta": np.array([0.3, 0.9]),
        "wavelength_nm": np.array(600.0),
        "R_pp_ps_sp_ss": np.array(powers)[:, 0],
    }


def xray():
    """Six samples with absorption and roughness from ``refnx.reflect.abeles``."""
    from refnx.reflect import abeles

    rng = np.random.default_rng(7)
    q = np.geomspace(5e-3, 0.5, 60)
    layers = np.zeros((6, 6, 4))  # thickness, sld, isld, roughness; unused rows repeat the backing
    R = np.zeros((6, q.size))
    for k in range(6):
        n = k % 5
        rows = np.zeros((n + 2, 4))
        rows[1:, 1], rows[1:, 2] = rng.uniform(1, 130, n + 1), rng.uniform(0.01, 8, n + 1)
        rows[1:-1, 0], rows[1:, 3] = rng.uniform(20, 300, n), rng.uniform(0, 5, n + 1)
        R[k] = abeles(q, rows)
        layers[k, : n + 2] = rows
    return {"q": q, "layers": layers, "n_layers": np.arange(6) % 5, "R": R}


def write(name, arrays, **about):
    path = OUT / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(arrays[k]).tobytes() for k in sorted(arrays))).hexdigest()
    about.update(numpy=np.__version__, python=platform.python_version(), sha256_arrays=digest, command="python tests/advanced/make_refs.py")
    (OUT / f"{name}.json").write_text(json.dumps(about, indent=2) + "\n")
    print(name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    write("aniso_pymoosh", anisotropic(), code="PyMoosh", version=version("PyMoosh"), licence="MIT", function="anisotropic.coefficients_ani")
    write("xrr_refnx", xray(), code="refnx", version=version("refnx"), licence="BSD-3-Clause", function="reflect.abeles")
