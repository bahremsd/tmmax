"""Generator for the FIX-04 overflow references and the master before-values.

Never imported by the tests. Three subcommands:

``byrnes``
    Write ``tests/reference/data/overflow_<id>.npz`` (+ provenance JSON) from
    Byrnes ``tmm`` 0.2.0 in float64. Run on the branch from the repository root.

``master``
    Run inside a master worktree (``PYTHONPATH`` set to the worktree root) to
    write the finite ``before`` arrays for the 35 < |Im delta| < 88 case and the
    deterministic sweep ``fix04_sweep_before_{f32,x64}.npz``. It exits with an
    error unless the imported ``tmmax`` lives inside ``TMMAX_ROOT``.

``--mode float32|x64`` (or ``auto``)
    Selects the suffix; ``auto`` uses the live JAX x64 flag.

Examples::

    python tools/make_reference_overflow.py byrnes
    PYTHONPATH=../tmmax-fix04-master TMMAX_ROOT=../tmmax-fix04-master \\
        python tools/make_reference_overflow.py master --mode float32
"""

from __future__ import annotations

import argparse
import datetime as _datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
if not os.environ.get("TMMAX_ROOT"):
    sys.path.insert(0, str(ROOT))

import numpy as np
from reference.overflow_cases import (
    BEFORE_IDS,
    CASES,
    LAMBDA,
    SWEEP_MATERIALS,
)

DATA_DIR = ROOT / "tests" / "reference" / "data"


def _tmmax_path() -> Path:
    import tmmax

    return Path(tmmax.__file__).resolve()


def _assert_under(root: Path) -> Path:
    path = _tmmax_path()
    root = Path(root).resolve()
    if root not in path.parents:
        raise SystemExit(f"tmmax resolved to {path}, which is not inside TMMAX_ROOT={root}")
    return path


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _content_hash(arrays: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(repr(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _provenance(arrays: dict, *, code: str, extra: dict) -> dict:
    info = {
        "code": code,
        "dtype": "float64",
        "numpy": np.__version__,
        "generator": "tools/make_reference_overflow.py",
        "created": _datetime.date.today().isoformat(),
        "tmmax_file": str(_tmmax_path()),
        "git_head": _git_head(),
        "content_sha256": _content_hash(arrays),
    }
    info.update(extra)
    return info


def _write(case_id: str, arrays: dict, provenance: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{case_id}.npz", **arrays)
    (out / f"{case_id}.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {case_id}")


# ---------------------------------------------------------------------------
# Byrnes references
# ---------------------------------------------------------------------------


def _case_nk(case) -> np.ndarray:
    import jax.numpy as jnp

    from tmmax.data import create_data, create_nk_list, material_distribution_to_set

    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    rows = [np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength))) for wavelength in case.wavelengths_m]
    return np.stack(rows).astype(np.complex128)


def _byrnes_grid(case):
    import tmm as byrnes

    nk = _case_nk(case)
    thickness = [np.inf, *case.thickness_m, np.inf]
    coherency = case.coherency()
    R = np.zeros((len(case.angles_rad), len(case.wavelengths_m)))
    T = np.zeros_like(R)
    for j, wavelength in enumerate(case.wavelengths_m):
        n_list = [complex(value) for value in nk[j]]
        n0 = n_list[0]
        for i, angle in enumerate(case.angles_rad):
            if abs(n0.imag) == 0.0:
                theta = float(np.arcsin(np.real(n0) * np.sin(angle) / np.real(n0)))
            else:
                theta = np.arcsin(np.real(n0) * np.sin(angle) / n0)
            if coherency is None:
                result = byrnes.coh_tmm(case.polarization, n_list, thickness, theta, wavelength)
            else:
                result = byrnes.inc_tmm(case.polarization, n_list, thickness, coherency, theta, wavelength)
            R[i, j] = result["R"]
            T[i, j] = result["T"]
    return R, T, nk


def run_byrnes() -> None:
    for case_id, case in CASES.items():
        R, T, nk = _byrnes_grid(case)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(T))):
            raise SystemExit(f"Byrnes is not finite for {case_id}: R={R}, T={T}")
        arrays = {"R": R, "T": T, "nk": nk}
        extra = {"case_id": case_id}
        _write(case_id, arrays, _provenance(arrays, code="tmm 0.2.0", extra=extra), DATA_DIR)


# ---------------------------------------------------------------------------
# Master before-values
# ---------------------------------------------------------------------------


def _sweep_stacks():
    rng = np.random.default_rng(1903)
    depths = [1, 2, 3, 5, 8, 12, 16, 20, 24, 28, 32, 36, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 100, 120, 140, 160, 180, 200, 220, 250, 280, 300]
    stacks = []
    for depth in depths:
        stacks.append(("mirror", depth))
    for _ in range(110):
        stacks.append(("random", int(rng.integers(1, 301))))
    specs = []
    for kind, depth in stacks:
        if kind == "mirror":
            labels = ["A" if index % 2 == 0 else "B" for index in range(depth)]
            thickness = [LAMBDA / (4 * SWEEP_MATERIALS[label].real) for label in labels]
        else:
            labels = []
            thickness = []
            for _ in range(depth):
                label = "ABC"[int(rng.integers(0, 3))]
                labels.append(label)
                thickness.append(float(rng.uniform(20e-9, 200e-9)))
        specs.append((labels, thickness))
    return specs


def _constant_table():
    wavelengths = np.asarray((1e-9, 1e-3), dtype=np.float64)
    data = np.zeros((len(SWEEP_MATERIALS), 3, wavelengths.size), dtype=np.float64)
    for index, name in enumerate(("air", "A", "B", "C")):
        nk = complex(SWEEP_MATERIALS[name])
        data[index, 0, :] = wavelengths
        data[index, 1, :] = nk.real
        data[index, 2, :] = nk.imag
    return data


def _sweep_arrays(mode: str) -> dict:
    import jax
    import jax.numpy as jnp

    from tmmax.angle import compute_layer_angles
    from tmmax.cascaded_matmul import coh_cascaded_matrix_multiplication, coh_matmul
    from tmmax.data import create_nk_list
    from tmmax.reflect_transmit import compute_rt
    from tmmax.tmm import tmm_coh_single_wl_angle_point
    from tmmax.wavevector import compute_kz

    data = _constant_table()
    data_j = jnp.asarray(data)
    pol = jnp.array([False], dtype=bool)
    angle = 0.0
    maximum = 300
    stacks = _sweep_stacks()

    rows = []
    for labels, thickness in stacks:
        index = {"A": 1, "B": 2, "C": 3}
        distribution = [0] + [index[label] for label in labels] + [0]
        dist_j = jnp.asarray(distribution, dtype=jnp.int32)
        thick_j = jnp.asarray(thickness)
        nk = create_nk_list(dist_j, data_j, jnp.asarray(LAMBDA))
        angles = compute_layer_angles(jnp.asarray(angle), nk, pol)
        kz = compute_kz(nk, angles, jnp.asarray(LAMBDA))
        phases = jnp.multiply(kz.at[1:-1].get(), thick_j)
        rt = jnp.squeeze(compute_rt(nk, angles, pol))
        rt_rows = rt.at[1:, :].get()

        stack = jnp.concat([jnp.expand_dims(phases, 1), rt_rows], axis=1)
        K = jnp.finfo(jnp.real(stack).dtype).maxexp // 4
        initial = jnp.eye(2, dtype=stack.dtype)

        def step(carry, row):
            result, _ = coh_matmul(carry, row)
            return result, jnp.max(jnp.abs(result))

        matrix, per_step = jax.lax.scan(step, initial, stack)
        max_carry = jnp.max(per_step)
        public = coh_cascaded_matrix_multiplication(phases=phases, rts=rt_rows)
        R, T = tmm_coh_single_wl_angle_point(data_j, dist_j, thick_j, jnp.asarray(LAMBDA), jnp.asarray(angle), pol)
        values = [np.asarray(public), np.asarray(R), np.asarray(T), np.asarray(max_carry), np.asarray(K)]
        if not all(np.all(np.isfinite(value)) for value in values):
            continue
        rows.append(
            {
                "labels": labels,
                "thickness": thickness,
                "distribution": distribution,
                "phases": np.asarray(phases),
                "rts": np.asarray(rt_rows),
                "matrix": np.asarray(public),
                "R": float(np.asarray(R)),
                "T": float(np.asarray(T)),
                "max_carry_log2": float(np.log2(float(np.asarray(max_carry)))) if float(np.asarray(max_carry)) > 0 else float("-inf"),
                "fired": bool(float(np.asarray(max_carry)) >= 2.0 ** float(np.asarray(K))),
            }
        )

    if not rows:
        raise SystemExit("no finite sweep stacks")
    if not any(row["fired"] for row in rows):
        raise SystemExit("no sweep stack reaches 2**K; normalisation never fires")

    n = len(rows)
    thickness = np.zeros((n, maximum))
    distribution = np.zeros((n, maximum + 2), dtype=np.int32)
    phases = np.zeros((n, maximum), dtype=np.complex128)
    rts = np.zeros((n, maximum, 2), dtype=np.complex128)
    n_layers = np.zeros(n, dtype=np.int32)
    matrix = np.zeros((n, 2, 2), dtype=np.complex128)
    R = np.zeros(n)
    T = np.zeros(n)
    max_log2 = np.zeros(n)
    fired = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        depth = len(row["thickness"])
        n_layers[i] = depth
        thickness[i, :depth] = row["thickness"]
        distribution[i, : depth + 2] = row["distribution"]
        phases[i, :depth] = row["phases"]
        rts[i, :depth] = row["rts"]
        matrix[i] = row["matrix"]
        R[i] = row["R"]
        T[i] = row["T"]
        max_log2[i] = row["max_carry_log2"]
        fired[i] = row["fired"]

    return {
        "thickness": thickness,
        "distribution": distribution,
        "n_layers": n_layers,
        "phases": phases,
        "rts": rts,
        "matrix": matrix,
        "R": R,
        "T": T,
        "max_carry_log2": max_log2,
        "fired": fired,
        "data": data,
        "wavelength": np.asarray(LAMBDA),
        "angle": np.asarray(angle),
        "mode": np.asarray(mode),
    }


def _master_before(case, mode: str) -> dict:
    import jax.numpy as jnp

    from tmmax.data import create_data, create_nk_list, material_distribution_to_set
    from tmmax.tmm import tmm

    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    R, T = tmm(
        list(case.names),
        jnp.asarray(case.thickness_m),
        jnp.asarray(case.wavelengths_m),
        jnp.asarray(case.angles_rad),
        coherency_list=None,
        polarization=case.polarization,
    )
    return {
        "R": np.asarray(R),
        "T": np.asarray(T),
        "nk": np.stack([np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength))) for wavelength in case.wavelengths_m]).astype(
            np.complex128
        ),
        "mode": np.asarray(mode),
    }


def run_master(mode: str) -> None:
    root = os.environ.get("TMMAX_ROOT")
    if not root:
        raise SystemExit("TMMAX_ROOT must point at the master worktree")
    path = _assert_under(Path(root))
    suffix = "f32" if mode == "float32" else "x64"
    for case_id in BEFORE_IDS:
        case = CASES[case_id]
        arrays = _master_before(case, mode)
        extra = {"case_id": f"{case_id}_before_{suffix}", "tmmax_root": str(Path(root).resolve())}
        _write(
            f"{case_id}_before_{suffix}",
            arrays,
            _provenance(arrays, code="tmmax master", extra=extra),
            DATA_DIR,
        )
    arrays = _sweep_arrays(mode)
    extra = {"case_id": f"fix04_sweep_before_{suffix}", "tmmax_root": str(Path(root).resolve())}
    _write(
        f"fix04_sweep_before_{suffix}",
        arrays,
        _provenance(arrays, code="tmmax master", extra=extra),
        DATA_DIR,
    )
    print(f"used tmmax at {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("byrnes", "master"))
    parser.add_argument("--mode", choices=("auto", "float32", "x64"), default="auto")
    args = parser.parse_args()
    if args.command == "byrnes":
        run_byrnes()
        return
    mode = args.mode
    if mode == "auto":
        import jax

        mode = "x64" if jax.config.jax_enable_x64 else "float32"
    run_master(mode)


if __name__ == "__main__":
    main()
