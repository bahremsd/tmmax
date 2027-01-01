"""Run one precision of the TEST-09 accuracy benchmark and write JSON.

Precision is chosen **only** by ``JAX_ENABLE_X64`` in the environment, before
JAX is imported; this module never calls ``jax.config.update``.  One process per
precision, as the guide requires.

    JAX_ENABLE_X64=0 python benchmarks/accuracy/run_accuracy.py \
        --expect-version 2.0.0 --out results_f32.json
    JAX_ENABLE_X64=1 python benchmarks/accuracy/run_accuracy.py \
        --expect-version 2.0.0 --out results_x64.json

The script records which ``tmmax`` package actually ran (path, version and the
git commit of the tree it was imported from), not the commit of the current
directory.  ``--expect-version`` makes a wrong-tree import a hard error.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# tests/ must come from the current tree; the current repo root is appended so a
# ``PYTHONPATH`` worktree (used for the historical run) still wins over it.
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

#: Reference transmittance at or below this is treated as the clamp/underflow
#: floor: excluded from the relative-T and optical-density errors.
FLOOR_T_REF = 1e-28
#: The guide's small-T cutoff for the relative error of T.
REL_T_MIN = 1e-300
#: D1 T2-rel relative tolerance (float32 / x64).
REL_T_TOL = {"float32": 1e-3, "float64": 1e-9}
#: D1 x64 agreement against the float64 reference.
X64_REF = 1e-12


def _t2_atol(n_layers: int) -> float:
    for bound, atol in ((10, 1e-5), (100, 1e-4), (1000, 3e-4)):
        if n_layers <= bound:
            return atol
    raise ValueError(f"no T2 tolerance for {n_layers} layers")


def _gate_commit(tree_root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(tree_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _tool_info(precision: str) -> dict:
    import jax
    import jaxlib
    import tmmax

    package = Path(tmmax.__file__).resolve().parent
    tree_root = package.parent
    return {
        "tmmax_path": str(package),
        "tmmax_tree": str(tree_root),
        "tmmax_version": tmmax.__version__,
        "tmmax_git_commit": _gate_commit(tree_root),
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "numpy_version": np.__version__,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "precision": precision,
    }


def _run_tmmax(case):
    import jax.numpy as jnp

    from cases import material_data

    data, distribution = material_data(case)
    thickness = jnp.asarray(np.asarray(case.thickness_m, dtype=np.float64))
    wavelengths = jnp.asarray(np.asarray(case.wavelengths_m, dtype=np.float64))
    angles = jnp.asarray(np.asarray(case.angles_rad, dtype=np.float64))

    if case.constants is None and case.incoherent is None:
        from tmmax.tmm import tmm

        R, T = tmm(
            list(case.labels), thickness, wavelengths, angles,
            polarization=case.polarization,
        )
        return np.asarray(R), np.asarray(T)

    polarization = jnp.asarray([case.polarization == "p"])
    if case.incoherent is None:
        from tmmax.tmm import vectorized_coh_tmm

        R, T = vectorized_coh_tmm(
            data, distribution, thickness, wavelengths, angles, polarization
        )
        return np.asarray(R), np.asarray(T)

    from tmmax.tmm import (
        find_coh_and_incoh_indices,
        vectorized_incoh_tmm,
    )

    coherency = jnp.asarray([1 if flag else 0 for flag in case.incoherent])
    groups_f, incoh_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))
    R, T = vectorized_incoh_tmm(
        data, distribution, thickness, groups_f, incoh_f, index_f,
        groups_b, index_b, wavelengths, angles, polarization,
    )
    return np.asarray(R), np.asarray(T)


def _byrnes_rt(case, nk):
    """Byrnes ``tmm`` 0.2.0 on exactly the oracle nk/d/wavelengths/angles."""
    import tmm

    thickness = [np.inf, *[float(x) for x in case.thickness_m], np.inf]
    if case.incoherent is None:
        coherency = None
    else:
        coherency = ["i"] + ["i" if flag else "c" for flag in case.incoherent] + ["i"]
    points = list(np.ndindex(len(case.angles_rad), len(case.wavelengths_m)))
    if case.byrnes_max_points < len(points):
        points = points[: case.byrnes_max_points]
    R = np.full((len(case.angles_rad), len(case.wavelengths_m)), np.nan)
    T = np.full_like(R, np.nan)
    for i, j in points:
        n_list = [complex(value) for value in nk[:, j]]
        if coherency is None:
            result = tmm.coh_tmm(
                case.polarization, n_list, thickness,
                float(case.angles_rad[i]), float(case.wavelengths_m[j]),
            )
        else:
            result = tmm.inc_tmm(
                case.polarization, n_list, thickness, coherency,
                float(case.angles_rad[i]), float(case.wavelengths_m[j]),
            )
        R[i, j] = result["R"]
        T[i, j] = result["T"]
    return R, T, points


def _metrics(case, R, T, R_ref, T_ref, R_byrnes, T_byrnes, lossless):
    finite = np.isfinite(R) & np.isfinite(T) & np.isfinite(R_ref) & np.isfinite(T_ref)
    dR = float(np.max(np.abs(R - R_ref)[finite])) if np.any(finite) else None
    dT = float(np.max(np.abs(T - T_ref)[finite])) if np.any(finite) else None

    # Reference T at or below the floor scale is not comparable in the working
    # precision: excluded from both the relative-T rule and the OD error.  The
    # guide's floor (tmmax T > 0) and its deep-zero twin (tmmax T == 0) are
    # counted separately; the underflow rule below keeps representable points.
    floor = finite & (T_ref <= FLOOR_T_REF)
    floor_positive = floor & (T > 0.0)
    floor_zero = floor & (T == 0.0)
    underflow = finite & (T == 0.0) & (T_ref > FLOOR_T_REF)
    rel_mask = finite & (T_ref > REL_T_MIN) & ~floor
    rel_t = np.abs(T - T_ref)[rel_mask] / T_ref[rel_mask]
    relT = float(np.max(rel_t)) if rel_t.size else None

    od_mask = finite & (T_ref > FLOOR_T_REF) & (T > 0.0)
    od_err = np.abs(np.log10(T[od_mask]) - np.log10(T_ref[od_mask]))
    odErr = float(np.max(od_err)) if od_err.size else None

    dtype_name = "float64" if R.dtype == np.float64 else "float32"
    abs_tol = X64_REF if dtype_name == "float64" else _t2_atol(case.n_layers)
    abs_flag = bool(
        (dR is not None and dR > abs_tol) or (dT is not None and dT > abs_tol)
    )
    rel_flag = bool(
        rel_t.size and np.any(rel_t > REL_T_TOL[dtype_name])
    )

    byrnes_mask = np.isfinite(R_byrnes) & np.isfinite(T_byrnes)
    if np.any(byrnes_mask):
        maxdiff = float(np.max(np.abs(R_byrnes - R_ref)[byrnes_mask]))
        maxdiff = max(maxdiff, float(np.max(np.abs(T_byrnes - T_ref)[byrnes_mask])))
    else:
        maxdiff = None

    metrics = {
        "dR": dR,
        "dT": dT,
        "relT": relT,
        "n_relT": int(np.count_nonzero(rel_mask)),
        "odErr": odErr,
        "n_underflow": int(np.count_nonzero(underflow)),
        "n_floor": int(np.count_nonzero(floor_positive)),
        "n_floor_zero": int(np.count_nonzero(floor_zero)),
        "floor_t_ref": FLOOR_T_REF,
        "min_floor_T": float(np.min(T[floor_positive])) if np.any(floor_positive) else None,
        "max_floor_T": float(np.max(T[floor_positive])) if np.any(floor_positive) else None,
        "n_nan": int(np.count_nonzero(np.isnan(R) | np.isnan(T))),
        "n_inf": int(np.count_nonzero(np.isinf(R) | np.isinf(T))),
        "energyErr": (
            float(np.max(np.abs(1.0 - R - T)[finite]))
            if lossless and np.any(finite) else None
        ),
        "lossless": bool(lossless),
        "abs_tol": abs_tol,
        "abs_flag": abs_flag,
        "rel_tol": REL_T_TOL[dtype_name],
        "rel_flag": rel_flag,
        "byrnes_maxdiff": maxdiff,
        "reference_disagreement": bool(maxdiff is not None and maxdiff > 1e-10),
        "byrnes_n_finite": int(np.count_nonzero(byrnes_mask)),
    }
    return metrics


def _case_is_lossless(case) -> bool:
    """Lossless only when every oracle n,k has k == 0 and no layer is incoherent."""
    if case.incoherent is not None and any(case.incoherent):
        return False
    from cases import oracle_nk

    nk = oracle_nk(case)
    return bool(np.all(nk.imag == 0.0))


def run_case(case, precision: str, lossless: bool) -> dict:
    _run_tmmax(case)  # warm-up: exclude JAX compilation from the timing
    started = time.perf_counter()
    R, T = _run_tmmax(case)
    elapsed = time.perf_counter() - started

    expected_dtype = np.float64 if precision == "float64" else np.float32
    if R.dtype != expected_dtype or T.dtype != expected_dtype:
        raise TypeError(
            f"{case.id}: expected {expected_dtype} under {precision}, "
            f"got R.dtype={R.dtype}, T.dtype={T.dtype}"
        )

    from cases import oracle_nk

    nk = oracle_nk(case)
    from oracle.smatrix_np import rt_oracle

    R_ref, T_ref = rt_oracle(
        nk,
        np.asarray(case.thickness_m, dtype=np.float64),
        np.asarray(case.wavelengths_m, dtype=np.float64),
        np.asarray(case.angles_rad, dtype=np.float64),
        case.polarization,
        None if case.incoherent is None else np.asarray(case.incoherent, dtype=bool),
    )

    byrnes_status = "ok"
    byrnes_error = None
    try:
        R_byrnes, T_byrnes, points = _byrnes_rt(case, nk)
    except Exception as error:  # never drop a case because Byrnes failed
        byrnes_status = "failed"
        byrnes_error = f"{type(error).__name__}: {error}"
        R_byrnes = np.full_like(R_ref, np.nan)
        T_byrnes = np.full_like(T_ref, np.nan)
        points = []

    metrics = _metrics(case, R, T, R_ref, T_ref, R_byrnes, T_byrnes, lossless)
    metrics.update(
        id=case.id,
        family=case.family,
        n_layers=case.n_layers,
        pol=case.polarization,
        wavelengths_m=[float(x) for x in case.wavelengths_m],
        angles_rad=[float(x) for x in case.angles_rad],
        nk_source="constants" if case.constants is not None else "database",
        ref_id=case.ref_id,
        status="ok",
        byrnes_status=byrnes_status,
        byrnes_error=byrnes_error,
        byrnes_points=len(points),
        runtime_s=elapsed,
        informational=True,
    )

    if case.family == "analytic":
        metrics["analytic"] = _analytic(case, R, T)
        metrics["values_R"] = np.asarray(R, dtype=np.float64).ravel().tolist()
        metrics["values_T"] = np.asarray(T, dtype=np.float64).ravel().tolist()
    if case.family == "angle":
        metrics["angle_deg"] = [float(np.degrees(a)) for a in case.angles_rad]
        metrics["angle_dR"] = [
            float(np.max(np.abs(R - R_ref)[i])) for i in range(R.shape[0])
        ]
        metrics["angle_dT"] = [
            float(np.max(np.abs(T - T_ref)[i])) for i in range(T.shape[0])
        ]
    if case.id == "block_qw_n26_s":
        good = np.isfinite(T) & np.isfinite(T_ref) & (T > 0) & (T_ref > FLOOR_T_REF)
        metrics["od_wavelengths_m"] = [
            float(w) for w in np.asarray(case.wavelengths_m)[good[0]]
        ]
        metrics["od_tmmax"] = [-float(np.log10(x)) for x in T[good]]
        metrics["od_ref"] = [-float(np.log10(x)) for x in T_ref[good]]
    return metrics


def _analytic(case, R, T):
    from reference import formulas

    block = {}
    if case.id == "an_brewster_p":
        theta = float(case.angles_rad[0])
        theta_exit = float(np.real(np.arccos(formulas.cos_theta(1.0, theta, 1.5))))
        coef = formulas.fresnel_rt(1.0, 1.5, theta, theta_exit)
        block["brewster_R_p"] = float(np.max(np.abs(R)))
        block["brewster_expected_R_p"] = float(np.abs(coef.r_p) ** 2)
    if case.family == "analytic" and case.id.startswith("an_tir"):
        block["tir_abs_1_minus_R"] = float(np.max(np.abs(1.0 - R)))
    return block


def _derived(metrics_by_id):
    derived = {}
    brew = metrics_by_id.get("an_brewster_p")
    if brew is not None and "analytic" in brew:
        derived["brewster_R_p"] = brew["analytic"]["brewster_R_p"]
        derived["brewster_expected_R_p"] = brew["analytic"]["brewster_expected_R_p"]
    tir = [m["analytic"]["tir_abs_1_minus_R"] for key, m in metrics_by_id.items()
           if key.startswith("an_tir") and "analytic" in m]
    if tir:
        derived["tir_abs_1_minus_R_max"] = float(max(tir))
    s = metrics_by_id.get("an_normal_s")
    p = metrics_by_id.get("an_normal_p")
    if s is not None and p is not None and "values_R" in s and "values_R" in p:
        rs, rp = np.asarray(s["values_R"]), np.asarray(p["values_R"])
        ts, tp = np.asarray(s["values_T"]), np.asarray(p["values_T"])
        derived["normal_max_dR_sp"] = float(np.max(np.abs(rs - rp)))
        derived["normal_max_dT_sp"] = float(np.max(np.abs(ts - tp)))
    return derived


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-layers", type=int, default=1000)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument(
        "--historical", action="store_true",
        help="record per-case crashes/wrong dtype instead of failing (old tree runs)",
    )
    parser.add_argument("--cases-only", action="store_true")
    args = parser.parse_args(argv)

    import jax

    precision = "float64" if jax.config.jax_enable_x64 else "float32"
    tool = _tool_info(precision)
    if tool["tmmax_version"] != args.expect_version:
        print(
            f"error: imported tmmax {tool['tmmax_version']!r} at {tool['tmmax_path']} "
            f"but --expect-version is {args.expect_version!r}",
            file=sys.stderr,
        )
        return 2

    from cases import all_cases

    cases = all_cases(args.max_layers)
    results = []
    if args.cases_only:
        cases = cases[:3]

    by_id = {}
    for case in cases:
        try:
            lossless = _case_is_lossless(case)
        except Exception:
            lossless = False
        try:
            entry = run_case(case, precision, lossless)
        except Exception as error:
            if not args.historical:
                raise
            entry = {
                "id": case.id, "family": case.family, "n_layers": case.n_layers,
                "pol": case.polarization, "status": "crash",
                "error_type": type(error).__name__, "error_message": str(error),
                "n_nan": None, "n_inf": None, "dR": None, "dT": None,
                "relT": None, "n_relT": 0, "odErr": None, "n_underflow": 0,
                "n_floor": 0, "n_floor_zero": None, "floor_t_ref": FLOOR_T_REF,
                "min_floor_T": None, "max_floor_T": None,
                "energyErr": None, "lossless": bool(lossless),
                "abs_tol": None, "abs_flag": False,
                "rel_tol": None, "rel_flag": False, "byrnes_status": "skipped",
                "byrnes_error": None, "byrnes_maxdiff": None,
                "reference_disagreement": False, "byrnes_n_finite": 0,
                "runtime_s": None, "informational": True, "ref_id": case.ref_id,
            }
        results.append(entry)
        by_id[case.id] = entry
        status = entry["status"]
        print(f"{case.id:<26} N={case.n_layers:<5} {status} "
              f"dR={entry['dR']} dT={entry['dT']}")

    document = {
        "schema_version": 1,
        "tool": tool,
        "derived": _derived(by_id),
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(document, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out} ({len(results)} cases, {precision})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
