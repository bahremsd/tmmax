"""Turn the committed accuracy JSON into RST tables and figures.

This is an edge script: it reads JSON, writes RST between markers and PNGs.  It
imports neither JAX nor matplotlib at module import, so the artifact test can
reuse :func:`summary_markdown`/table rendering without plotting.

    python benchmarks/accuracy/report.py results_f32.json results_x64.json \
        --before benchmarks/accuracy/results/1.1.5 --docs docs/source

Every number on the accuracy page comes from these JSON files; none is typed by
hand in the RST.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "1.2.0"
BEFORE_DIR = Path(__file__).resolve().parent / "results" / "1.1.5"

START = ".. accuracy-tables-start"
END = ".. accuracy-tables-end"

#: Absolute floors for the regression checker: a value fails only when it is
#: above ``factor`` times the committed value AND above the floor below.
ABS_FLOOR = {"float32": 1e-6, "float64": 1e-12}
#: Relative-error floors for the regression checker (float32 / x64).
REL_FLOOR = {"float32": 1e-4, "float64": 1e-9}
OD_FLOOR = {"float32": 1e-4, "float64": 1e-9}

REQUIRED_KEYS = ("schema_version", "tool", "cases")


def load_results(path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in REQUIRED_KEYS:
        if key not in document:
            raise ValueError(f"{path}: missing {key!r}")
    if document["schema_version"] != 1:
        raise ValueError(f"{path}: unsupported schema_version {document['schema_version']!r}")
    return document


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)):
        return str(value)
    return f"{value:.2e}"


def _precision(document) -> str:
    return "float64" if document["tool"].get("precision") == "float64" else "float32"


def summary_table(document) -> str:
    """RST list-table of one precision, from JSON only."""
    precision = _precision(document)
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 30 6 5 10 10 10 10 6 8 8",
        "",
        "   * - Case",
        "     - N",
        "     - pol",
        r"     - max \|dR\|",
        r"     - max \|dT\|",
        "     - rel T err",
        "     - OD err",
        "     - NaN/Inf",
        "     - abs tier",
        "     - rel tier",
    ]
    for case in document["cases"]:
        status = case.get("status", "ok")
        if status != "ok":
            cells = [
                case["id"], str(case["n_layers"]), case["pol"],
                status, case.get("error_type", ""), "", "", "", "", "",
            ]
        else:
            cells = [
                case["id"],
                str(case["n_layers"]),
                case["pol"],
                _fmt(case.get("dR")),
                _fmt(case.get("dT")),
                _fmt(case.get("relT")),
                _fmt(case.get("odErr")),
                f"{case.get('n_nan', 0)}/{case.get('n_inf', 0)}",
                "fail" if case.get("abs_flag") else "ok",
                "fail" if case.get("rel_flag") else "ok",
            ]
        lines.append("   * - " + "\n     - ".join(cells))
    lines.append("")
    lines.append(f"Precision: {precision}. Runtime is indicative and not asserted.")
    return "\n".join(lines)


def before_after_table(before, after) -> str:
    """Before the fixes vs current status per case, generated."""
    before_by_id = {case["id"]: case for case in before["cases"]}
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 34 12 12 12 12",
        "",
        "   * - Case",
        "     - status before",
        "     - NaN/Inf before",
        "     - current status",
        "     - current NaN/Inf",
    ]
    for case in after["cases"]:
        old = before_by_id.get(case["id"], {})
        lines.append(
            "   * - "
            + "\n     - ".join([
                case["id"],
                str(old.get("status", "missing")),
                f"{old.get('n_nan')}/{old.get('n_inf')}",
                str(case.get("status", "ok")),
                f"{case.get('n_nan')}/{case.get('n_inf')}",
            ])
        )
    return "\n".join(lines)


def _figures(docs_dir, f32, x64, before):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(docs_dir) / "_static" / "accuracy"
    out.mkdir(parents=True, exist_ok=True)

    def mirror_points(document):
        cases = [c for c in document["cases"] if c["family"] == "mirror"
                 and c.get("status") == "ok"]
        ns = sorted({c["n_layers"] for c in cases})
        vals = []
        for n in ns:
            subset = [c["dR"] for c in cases if c["n_layers"] == n and c["dR"] is not None]
            vals.append(max(subset) if subset else None)
        return ns, vals

    fig, ax = plt.subplots(figsize=(6, 4))
    for document, label in ((f32, "float32"), (x64, "x64")):
        ns, vals = mirror_points(document)
        pairs = [(n, v) for n, v in zip(ns, vals) if v]
        ax.plot([p[0] for p in pairs], [p[1] for p in pairs], marker="o", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("finite layers")
    ax.set_ylabel("max |R_tmmax - R_reference|")
    ax.set_title("Quarter-wave mirror: error vs number of layers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "error_vs_layers.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for document, label in ((f32, "float32"), (x64, "x64")):
        for case in document["cases"]:
            if case["family"] != "angle" or case.get("status") != "ok":
                continue
            ax.plot(case["angle_deg"], case["angle_dR"],
                    marker="o", label=f"{label} R ({case['pol']})")
    ax.set_yscale("log")
    ax.set_xlabel("incidence angle (deg)")
    ax.set_ylabel("max |R_tmmax - R_reference|")
    ax.set_title("Quickstart stack: error vs angle")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out / "error_vs_angle.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    blocking = [c for c in f32["cases"] if c["id"] == "block_qw_n26_s"][0]
    waves = [w * 1e9 for w in blocking["od_wavelengths_m"]]
    ax.plot(waves, blocking["od_ref"], label="reference OD")
    ax.plot(waves, blocking["od_tmmax"], "--", label="tmmax OD (float32)")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("optical density -log10(T)")
    ax.set_title("Blocking filter (26-layer mirror): optical density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "blocking_od.png", dpi=120)
    plt.close(fig)



def _row(cells) -> str:
    return "   * - " + "\n     - ".join(str(cell) for cell in cells)


def floor_table(document) -> str:
    """Underflow/floor counts and the measured floor values, from JSON only."""
    precision = _precision(document)
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 34 5 12 8 10 12 12",
        "",
        "   * - Case",
        "     - N",
        "     - n_underflow",
        "     - n_floor",
        "     - n_floor_zero",
        "     - min_floor_T",
        "     - max_floor_T",
    ]
    mins = []
    maxs = []
    for case in document["cases"]:
        if case.get("status") != "ok":
            continue
        minimum = case.get("min_floor_T")
        maximum = case.get("max_floor_T")
        if minimum is not None:
            mins.append(minimum)
        if maximum is not None:
            maxs.append(maximum)
        lines.append(_row([
            case["id"],
            case["n_layers"],
            case.get("n_underflow", 0),
            case.get("n_floor", 0),
            case.get("n_floor_zero", 0),
            _fmt(minimum),
            _fmt(maximum),
        ]))
    lines.append("")
    lines.append(f"Precision: {precision}; the floor cutoff is reference T <= 1e-28.")
    if mins and maxs:
        lines.append(
            "Measured floor range for this precision: "
            f"min {min(mins):.2e} to max {max(maxs):.2e}."
        )
    return "\n".join(lines)


def cases_table(document) -> str:
    """Wavelengths (nm), angles (deg) and nk source per case, from JSON only."""
    precision = _precision(document)
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 30 8 30 24 12",
        "",
        "   * - Case",
        "     - N",
        "     - wavelengths (nm)",
        "     - angles (deg)",
        "     - nk source",
    ]
    for case in document["cases"]:
        if case.get("status") != "ok":
            continue
        waves = ", ".join(f"{w * 1e9:.1f}" for w in case["wavelengths_m"])
        angles = ", ".join(f"{math.degrees(a):.1f}" for a in case["angles_rad"])
        lines.append(_row([
            case["id"],
            case["n_layers"],
            waves,
            angles,
            case.get("nk_source", ""),
        ]))
    lines.append("")
    lines.append(f"Precision: {precision}.")
    return "\n".join(lines)


def analytic_table(f32, x64) -> str:
    """Closed-form checks (values from tests/reference/formulas.py), from JSON."""
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 46 27 27",
        "",
        "   * - Check",
        "     - float32",
        "     - x64",
    ]
    rows = []
    for key, label in (
        ("brewster_R_p", r"Brewster measured \|R_p\|"),
        ("brewster_expected_R_p", r"Brewster formula \|R_p\| (formulas.fresnel_rt)"),
        ("tir_abs_1_minus_R_max", r"TIR max \|1 - R\|"),
        ("normal_max_dR_sp", r"normal incidence max \|R_s - R_p\|"),
        ("normal_max_dT_sp", r"normal incidence max \|T_s - T_p\|"),
    ):
        rows.append([label, _fmt(f32["derived"].get(key)), _fmt(x64["derived"].get(key))])
    for row in rows:
        lines.append(_row(row))
    return "\n".join(lines)


def energy_table(document) -> str:
    """``|1 - R - T|`` for the lossless cases, from JSON only."""
    precision = _precision(document)
    lines = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 60 20 20",
        "",
        "   * - Lossless case",
        r"     - max \|1 - R - T\|",
        "     - N",
    ]
    any_row = False
    for case in document["cases"]:
        if case.get("status") != "ok" or not case.get("lossless"):
            continue
        any_row = True
        lines.append(_row([case["id"], _fmt(case.get("energyErr")), case["n_layers"]]))
    if not any_row:
        lines.append(_row(["(no lossless case)", "n/a", 0]))
    lines.append("")
    lines.append(f"Precision: {precision}. Lossy cases are excluded.")
    return "\n".join(lines)


def render(docs_dir, f32, x64, before):
    """Return the full text that belongs between the RST markers."""
    parts = [
        ".. This block is generated by benchmarks/accuracy/report.py; do not edit.",
        "",
        "**Quarter-wave mirrors and the wider case set, float32**",
        "",
        summary_table(f32),
        "",
        "**The same cases in x64**",
        "",
        summary_table(x64),
        "",
        "**Case inputs: wavelengths, angles and nk source, float32**",
        "",
        cases_table(f32),
        "",
        "**Closed-form checks** (values from ``tests/reference/formulas.py``)",
        "",
        analytic_table(f32, x64),
        "",
        "**Lossless energy check: max |1 - R - T|, float32**",
        "",
        energy_table(f32),
        "",
        "**Lossless energy check: max |1 - R - T|, x64**",
        "",
        energy_table(x64),
        "",
        "**Underflow and floor counts, float32**",
        "",
        floor_table(f32),
        "",
        "**Underflow and floor counts, x64**",
        "",
        floor_table(x64),
    ]
    if before is not None:
        parts += [
            "",
            "**Before and after the fixes of 2.0.0** (before: the code on GitHub in October 2026; its failures are recorded as they were)",
            "",
            before_after_table(before, f32),
        ]
    flagged = [c["id"] for c in f32["cases"] if c.get("abs_flag") or c.get("rel_flag")]
    parts += ["", f"Tier flags are true for: {', '.join(flagged) if flagged else 'no case'}."]
    return "\n".join(parts) + "\n"


def write_tables(rst_path, block: str) -> None:
    path = Path(rst_path)
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{path}: missing {START!r}/{END!r} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n\n{block}\n{END}{tail}", encoding="utf-8", newline="\n")


def block_from_rst(rst_path) -> str:
    text = Path(rst_path).read_text(encoding="utf-8")
    _, rest = text.split(START, 1)
    block, _ = rest.split(END, 1)
    return block.strip()


def _error(case, key, precision):
    if key in ("dR", "dT"):
        return case.get(key), ABS_FLOOR[precision]
    if key == "relT":
        return case.get(key), REL_FLOOR[precision]
    return case.get("odErr"), OD_FLOOR[precision]


def check_regression(fresh, committed, *, factor=3.0, max_layers=200) -> list[str]:
    """Return a list of problems; empty means the fresh run matches the baseline."""
    precision = _precision(fresh)
    old = {case["id"]: case for case in committed["cases"]}
    problems = []
    for case in fresh["cases"]:
        if case["n_layers"] > max_layers:
            continue
        base = old.get(case["id"])
        if base is None:
            problems.append(f"{case['id']}: missing from the committed baseline")
            continue
        if case.get("status") != base.get("status"):
            problems.append(
                f"{case['id']}: status {base.get('status')} -> {case.get('status')}"
            )
            continue
        if case.get("status") != "ok":
            continue
        for key in ("n_nan", "n_inf"):
            if (case.get(key) or 0) > (base.get(key) or 0):
                problems.append(f"{case['id']}: {key} {base.get(key)} -> {case.get(key)}")
        for flag in ("abs_flag", "rel_flag"):
            if case.get(flag) and not base.get(flag):
                problems.append(f"{case['id']}: {flag} turned true")
        for key in ("dR", "dT", "relT", "odErr"):
            value, floor = _error(case, key, precision)
            baseline = base.get(key)
            if value is None or baseline is None:
                continue
            if value > factor * baseline and value > floor:
                problems.append(
                    f"{case['id']}: {key} {baseline:.3e} -> {value:.3e} "
                    f"(>{factor:g}x and >{floor:.0e})"
                )
    fresh_ids = {case["id"] for case in fresh["cases"] if case["n_layers"] <= max_layers}
    old_ids = {cid for cid, case in old.items() if case["n_layers"] <= max_layers}
    missing = sorted(old_ids - fresh_ids)
    if missing:
        problems.append(f"cases missing from the fresh run: {missing}")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Floors: absolute dR/dT 1e-6 (float32) or 1e-12 (x64); "
            "relT 1e-4 (float32) or 1e-9 (x64); OD 1e-4 (float32) or 1e-9 (x64)."
        ),
    )
    parser.add_argument("f32", type=Path)
    parser.add_argument("x64", type=Path)
    parser.add_argument("--before", type=Path, default=None)
    parser.add_argument("--docs", type=Path, default=Path("docs/source"))
    parser.add_argument("--check-against", type=Path, default=None)
    parser.add_argument("--factor", type=float, default=3.0)
    parser.add_argument("--max-layers", type=int, default=200)
    args = parser.parse_args(argv)

    f32 = load_results(args.f32)
    x64 = load_results(args.x64)

    if args.check_against is not None:
        committed_f32 = load_results(args.check_against / "results_f32.json")
        committed_x64 = load_results(args.check_against / "results_x64.json")
        problems = check_regression(
            f32, committed_f32, factor=args.factor, max_layers=args.max_layers
        )
        problems += check_regression(
            x64, committed_x64, factor=args.factor, max_layers=args.max_layers
        )
        for problem in problems:
            print(problem, file=sys.stderr)
        if problems:
            print(f"{len(problems)} regression problem(s)", file=sys.stderr)
            return 1
        print("accuracy regression check: ok")
        return 0

    before = None
    if args.before is not None:
        before_path = args.before
        if before_path.is_dir():
            before_path = before_path / "results_f32.json"
        before = load_results(before_path)

    rst = args.docs / "user_guide" / "accuracy.rst"
    write_tables(rst, render(args.docs, f32, x64, before))
    _figures(args.docs, f32, x64, before)
    print(f"wrote tables into {rst} and figures into {args.docs / '_static' / 'accuracy'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
