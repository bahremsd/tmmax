#!/usr/bin/env python3
"""Manual recorder for the golden-master files (never run in CI).

Golden data must come from a source checkout of the baseline commit
(``72617e8`` = GitHub master ``dc4b904``), imported via ``--source``. The
recorder refuses to run when the checkout's git SHA or the imported
``tmmax.__file__`` do not match.

Usage (from the repository root):

    python tools/regen_golden.py --source <baseline-worktree> \
        --expect-sha 72617e8040987cd22566cb9c4d79432e4e1a599e --why "TEST-01"

    python tools/regen_golden.py --source <baseline-worktree> \
        --expect-sha <sha> --dump-hashes

    python tools/regen_golden.py --source <baseline-worktree> \
        --expect-sha <sha> --verify-known-bugs
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
UPSTREAM_LABEL = "dc4b904"
BASELINE_SHA = "72617e8040987cd22566cb9c4d79432e4e1a599e"


def _git_head(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _checkout_import(source: Path, expect_sha: str):
    if not source.is_dir():
        raise SystemExit(f"BLOCKED TEST-01: source checkout {source} does not exist")
    head = _git_head(source)
    if head != expect_sha:
        raise SystemExit(f"BLOCKED TEST-01: source HEAD {head} != expected {expect_sha}")
    # Import tests data first (from this repo), then put the baseline tmmax first.
    sys.path.insert(0, str(source))
    import tmmax

    imported = Path(tmmax.__file__).resolve()
    try:
        inside = imported.is_relative_to(source.resolve())
    except AttributeError:  # pragma: no cover - Python < 3.9 fallback
        inside = str(imported).startswith(str(source.resolve()))
    if not inside:
        raise SystemExit(f"BLOCKED TEST-01: tmmax imported from {imported}, not inside {source}")
    return tmmax


def _nk_sha256() -> str:
    from tests.golden.cases import NK_FILES

    digest = hashlib.sha256()
    for relative in sorted(NK_FILES):
        digest.update(relative.encode("utf-8"))
        digest.update((REPO_ROOT / relative).read_bytes())
    return digest.hexdigest()


def _provenance(why: str, source: Path) -> dict:
    import jax
    import jaxlib

    return {
        "why": why,
        "source_local_sha": _git_head(source),
        "upstream_label": UPSTREAM_LABEL,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": jax.default_backend(),
        "x64": bool(jax.config.jax_enable_x64),
        "byrnes_tmm": importlib.metadata.version("tmm"),
        "nk_sha256": _nk_sha256(),
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _case_meta(case) -> dict:
    return {
        "function": case.function,
        "status": case.status,
        "fixed_in": None,
        "bug_id": case.bug_id,
        "n_layers": case.n_layers,
        "rng": case.rng,
    }


def _collect(case):
    from tests.golden.runners import byrnes_reference, run_case

    outputs = run_case(case)
    if case.status == "known_bug":
        outputs = dict(outputs)
        outputs.update(byrnes_reference(case))
    return outputs


def _max_error(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if np.isnan(expected).any() or np.isnan(actual).any():
        return float("inf")
    return float(np.max(np.abs(actual - expected)))


def _verify_known_bugs(cases) -> int:
    from tests._contract import assert_tier, t2_atol

    problems = 0
    for case in cases:
        if case.status != "known_bug":
            continue
        outputs = _collect(case)
        if case.bug_id == "x64_crash":
            print(f"{case.id}: x64-only bug, passes in float32 (skipped)")
            continue

        atol = t2_atol(case.n_layers)
        abs_failed = False
        nan_changed = False
        negative_t = False
        relative_only = False
        for key in ("R", "T"):
            actual = np.asarray(outputs[key])
            expected = np.asarray(outputs[f"ref_{key}"], dtype=actual.dtype)
            error = _max_error(actual, expected)
            actual_nan = np.isnan(actual)
            expected_nan = np.isnan(expected)
            if not np.array_equal(actual_nan, expected_nan):
                nan_changed = True
                category = "NaN pattern"
            else:
                mask = ~expected_nan
                diff = np.abs(actual[mask].astype(np.float64) - expected[mask].astype(np.float64))
                if diff.size and float(np.max(diff)) > atol:
                    abs_failed = True
                    category = f"absolute T2 (atol {atol:.0e})"
                else:
                    try:
                        assert_tier(
                            actual,
                            expected,
                            tier="T2",
                            n_layers=case.n_layers,
                            is_T=(key == "T"),
                        )
                        category = "passes"
                    except AssertionError:
                        relative_only = True
                        category = "relative T2 only"
            if key == "T" and np.any(actual < 0):
                negative_t = True
                category += " + T < 0"
            print(f"{case.id}: max|d{key}| = {error:.3e} vs Byrnes -> {category}")

        shows_bug = abs_failed or nan_changed or negative_t
        if not shows_bug:
            problems += 1
            print(f"PROBLEM {case.id}: only shows the bug through the {'relative tier' if relative_only else 'passing values'}")
    return problems


def _dump_hashes(cases) -> None:
    from tests._contract import content_hash

    for case in cases:
        print(f"{case.id} {content_hash(_collect(case))}")


def _self_checks():
    """Abort recording if the physics sanity checks fail."""
    import jax.numpy as jnp

    from tmmax.data import create_data, create_nk_list, material_distribution_to_set
    from tmmax.tmm import tmm

    material_list = ["Air", "TiO2", "Air"]
    thickness = jnp.asarray([100e-9])
    wavelength = jnp.asarray([550e-9])
    angle = jnp.asarray([0.0])
    R_s, _ = tmm(material_list, thickness, wavelength, angle, polarization="s")
    R_p, _ = tmm(material_list, thickness, wavelength, angle, polarization="p")
    if float(jnp.max(jnp.abs(R_s - R_p))) > 1e-6:
        raise SystemExit("BLOCKED TEST-01: r_p = -r_s check failed (R_s != R_p)")

    material_set, distribution = material_distribution_to_set(material_list)
    data = create_data(material_set)
    nk = np.asarray(create_nk_list(distribution, data, wavelength[0]))
    n0, n1, n2 = complex(nk[0]), complex(nk[1]), complex(nk[2])
    r01 = (n0 - n1) / (n0 + n1)
    r12 = (n1 - n2) / (n1 + n2)
    delta = 2 * np.pi * n1 * 100e-9 / 550e-9
    phase = np.cos(2 * delta) + 0j
    numerator = abs(r01) ** 2 + abs(r12) ** 2 + 2 * (r01 * r12).real * phase.real
    denominator = 1 + abs(r01 * r12) ** 2 + 2 * (r01 * r12).real * phase.real
    airy = numerator / denominator
    if abs(float(R_s[0, 0]) - airy) > 1e-5:
        raise SystemExit(f"BLOCKED TEST-01: single-film analytic check failed (tmmax {float(R_s[0, 0]):.6f}, Airy {airy:.6f})")
    print("self-checks OK: r_p = -r_s and single-film Airy formula")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--expect-sha", default=BASELINE_SHA)
    parser.add_argument("--why", default="TEST-01 manual record")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "tests" / "golden")
    parser.add_argument("--dump-hashes", action="store_true")
    parser.add_argument("--verify-known-bugs", action="store_true")
    args = parser.parse_args()

    from tests._contract import content_hash
    from tests.golden.cases import select

    _checkout_import(args.source, args.expect_sha)
    cases = select(args.only)

    if args.dump_hashes:
        _dump_hashes(cases)
        return 0
    if args.verify_known_bugs:
        return 1 if _verify_known_bugs(cases) else 0

    _self_checks()

    data_dir = args.out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"provenance": {}, "cases": {}}

    if args.only is None:
        current_ids = {case.id for case in cases}
        for stale_id in [cid for cid in manifest["cases"] if cid not in current_ids]:
            del manifest["cases"][stale_id]
            stale_path = data_dir / f"{stale_id}.npz"
            if stale_path.exists():
                stale_path.unlink()
            print(f"dropped stale case {stale_id}")

    for case in cases:
        arrays = _collect(case)
        np.savez_compressed(data_dir / f"{case.id}.npz", **arrays)
        meta = _case_meta(case)
        meta["arrays"] = sorted(arrays)
        meta["content_sha256"] = content_hash(arrays)
        manifest["cases"][case.id] = meta
        print(f"recorded {case.id} ({len(arrays)} arrays)")

    manifest["provenance"] = _provenance(args.why, args.source)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path} with {len(manifest['cases'])} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
