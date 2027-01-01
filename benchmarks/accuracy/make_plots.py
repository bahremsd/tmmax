"""Accuracy plots of tmmax against the TEST-05 float64 oracle references.

Run from the repository root::

    python benchmarks/accuracy/make_plots.py

Images go to ``benchmarks/accuracy/output/`` (not committed). This is the data
side of the TEST-09 accuracy page; the published notebook belongs to TEST-09.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

OUT_DIR = Path(__file__).resolve().parent / "output"

KNOWN_BUG_IDS = ("oracle_grazing_near_s", "oracle_grazing_near_p", "oracle_scalar_pol_s")


def _is_known_bug(case_id):
    """Known-bug cases that are plotted are labelled; grazing/scalar stay out."""
    return case_id.startswith("oracle_ge50_ir")


def _max_error(actual, expected, mask):
    diff = np.abs(np.asarray(actual) - np.asarray(expected))[mask]
    return float(np.max(diff)) if diff.size else 0.0


def collect():
    """Return ``(rows, angle_rows, mode)`` of tmmax error vs the references."""
    import jax

    from reference.cases_oracle import CASES_BY_ID
    from reference.refs import load_refs
    from reference.registry import run_case

    mode = "x64" if jax.config.jax_enable_x64 else "float32"
    refs = load_refs()
    rows = []
    angle_rows = []
    for case_id, ref in sorted(refs.items()):
        if case_id in KNOWN_BUG_IDS:
            continue
        case = CASES_BY_ID[case_id]
        mask = ref.accepted_mask() & ~ref.tag_mask("high_condition")
        R, T = run_case(case)
        rows.append(
            {
                "case_id": case_id,
                "n_layers": case.n_layers,
                "R": _max_error(R, ref.R, mask),
                "T": _max_error(T, ref.T, mask),
                "known_bug": _is_known_bug(case_id),
            }
        )
        if case_id.startswith("oracle_angle_"):
            err_R = np.abs(np.asarray(R) - ref.R)
            err_T = np.abs(np.asarray(T) - ref.T)
            for i, theta in enumerate(ref.theta):
                finite = mask[i]
                if not np.any(finite):
                    continue
                angle_rows.append(
                    {
                        "case_id": case_id,
                        "angle_deg": float(np.degrees(theta)),
                        "R": float(np.max(err_R[i][finite])),
                        "T": float(np.max(err_T[i][finite])),
                    }
                )
    return rows, angle_rows, mode


def plot(rows, angle_rows, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    plain = [row for row in rows if not row["known_bug"]]
    bug = [row for row in rows if row["known_bug"]]
    ax.scatter([r["n_layers"] for r in plain], [r["R"] for r in plain], label="R", marker="o")
    ax.scatter([r["n_layers"] for r in plain], [r["T"] for r in plain], label="T", marker="x")
    if bug:
        ax.scatter(
            [r["n_layers"] for r in bug],
            [r["R"] for r in bug],
            label="R (known bug)",
            marker="s",
            facecolors="none",
        )
        ax.scatter(
            [r["n_layers"] for r in bug],
            [r["T"] for r in bug],
            label="T (known bug)",
            marker="D",
            facecolors="none",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("finite layers")
    ax.set_ylabel("max |tmmax - reference|")
    ax.set_title(f"tmmax {mode} vs TEST-05 references")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "accuracy_vs_layers.png", dpi=120)
    fig.savefig(OUT_DIR / "accuracy_vs_layers.svg")
    plt.close(fig)

    if angle_rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        for pol, marker in (("_s", "o"), ("_p", "x")):
            subset = [r for r in angle_rows if r["case_id"].endswith(pol)]
            if subset:
                ax.plot(
                    [r["angle_deg"] for r in subset],
                    [r["R"] for r in subset],
                    marker=marker,
                    label=f"R ({pol[1]})",
                )
                ax.plot(
                    [r["angle_deg"] for r in subset],
                    [r["T"] for r in subset],
                    marker=marker,
                    linestyle="--",
                    label=f"T ({pol[1]})",
                )
        ax.set_yscale("log")
        ax.set_xlabel("incidence angle (deg)")
        ax.set_ylabel("max |tmmax - reference|")
        ax.set_title(f"tmmax {mode} accuracy vs angle")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "accuracy_vs_angle.png", dpi=120)
        fig.savefig(OUT_DIR / "accuracy_vs_angle.svg")
        plt.close(fig)


def main():
    rows, angle_rows, mode = collect()
    plot(rows, angle_rows, mode)
    print(f"tmmax {mode} vs references: {len(rows)} cases")
    for row in sorted(rows, key=lambda r: r["n_layers"]):
        flag = "  [known bug]" if row["known_bug"] else ""
        print(
            f"  {row['case_id']:<28} {row['n_layers']:>4} layers  "
            f"max|dR|={row['R']:.2e} max|dT|={row['T']:.2e}{flag}"
        )
    print(f"wrote {OUT_DIR}/accuracy_vs_layers.png and accuracy_vs_angle.png")


if __name__ == "__main__":
    main()
