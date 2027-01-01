"""Manual generator for the frozen Byrnes ``tmm`` 0.2.0 cross-code references.

Never imported by the test suite and never run in CI. It feeds the same ``nk``
(``tmmax.data.create_nk_list``, upcast to complex128) to Byrnes ``coh_tmm`` /
``inc_tmm`` in float64 and writes ``tests/reference/data/<id>.npz`` plus a
provenance JSON.

Run from the repository root::

    python tools/make_reference_tmm.py
"""

from __future__ import annotations

import argparse
import datetime as _datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import tmm
from reference import cases_core  # noqa: F401  (populates REGISTRY)
from reference.registry import REGISTRY, RefCase, case_nk

DSEC = "tests/reference/data"


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def content_hash(arrays: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(repr(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _coherency(case: RefCase):
    flags = case.stack.incoherent
    if flags is None:
        return None
    return ["i"] + ["i" if flag else "c" for flag in flags] + ["i"]


def byrnes_grid(case: RefCase, nk: np.ndarray):
    thickness = [np.inf, *case.stack.thickness_m, np.inf]
    coherency = _coherency(case)
    R = np.zeros((len(case.angles_rad), len(case.wavelengths_m)))
    T = np.zeros_like(R)
    for j, wavelength in enumerate(case.wavelengths_m):
        n_list = list(nk[j])
        for i, angle in enumerate(case.angles_rad):
            if coherency is None:
                result = tmm.coh_tmm(case.polarization, n_list, thickness, angle, wavelength)
            else:
                result = tmm.inc_tmm(case.polarization, n_list, thickness, coherency, angle, wavelength)
            R[i, j] = result["R"]
            T[i, j] = result["T"]
    return R, T


def make(case: RefCase, out: Path) -> None:
    nk = np.asarray(case_nk(case), dtype=np.complex128)
    R, T = byrnes_grid(case, nk)
    arrays = {"R": R, "T": T, "nk": nk}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{case.id}.npz", **arrays)
    provenance = {
        "case_id": case.id,
        "code": "tmm 0.2.0",
        "dtype": "float64",
        "nk_source": f"tmmax.data.create_nk_list @ {git_head()}",
        "numpy": np.__version__,
        "generator": "tools/make_reference_tmm.py",
        "created": _datetime.date.today().isoformat(),
        "content_sha256": content_hash(arrays),
    }
    (out / f"{case.id}.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / DSEC)
    parser.add_argument("--only", action="append", default=None)
    args = parser.parse_args()
    ids = args.only or [case_id for case_id, case in REGISTRY.items() if case.kind == "cross_code"]
    for case_id in ids:
        make(REGISTRY[case_id], args.out)
        print(f"wrote {case_id}")


if __name__ == "__main__":
    main()
