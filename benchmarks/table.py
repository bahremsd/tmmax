"""Write the tables of ``docs/source/user_guide/benchmarks.rst`` from stored results: ``python benchmarks/table.py``."""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "docs" / "source" / "_includes" / "benchmarks"


def ms(s):
    return f"{1e3 * s:.3g}"


def table(header, rows):
    out = [".. list-table::", "   :header-rows: 1", ""]
    for row in (header, *rows):
        out += [f"   {'* -' if i == 0 else '  -'} {cell}" for i, cell in enumerate(row)]
    return "\n".join(out) + "\n"


def describe(env):
    return f"{env['cpu']}, {env.get('cores_of_the_job', env['cores'])} cores; {', '.join(env['devices'])}; jax {env['jax']}, tmmax {env['tmmax']}, {'double' if env['x64'] else 'single'} precision."


def forward(data):
    found = {(r["engine"], r["layers"], r["angles"], r["wavelengths"]): r for r in data["rows"] if r["group"] == "forward"}
    rows = []
    for (engine, n, a, w), new in found.items():
        if engine != "spectrum":
            continue
        old = found[("tmm 1.0 kernel", n, a, w)]
        rows.append((n, f"{a} x {w}", ms(new["median_s"]), ms(old["median_s"]), f"{old['median_s'] / new['median_s']:.1f}", f"{new['compile_s']:.1f}", f"{new['max_error']:.0e}"))
    return table(("Layers", "Angles x wavelengths", "``spectrum`` (ms)", "kernel of 1.0 (ms)", "Ratio", "Compilation (s)", "Largest error"), rows)


def gradient(data):
    found = {(r["engine"], r["layers"]): r for r in data["rows"] if r["group"] == "gradient"}
    size = lambda r: f"{r['temp_bytes'] / 1e6:.2g}" if r["temp_bytes"] is not None else "?"
    rows = [(n, ms(new["median_s"]), ms(found[("tmm 1.0 kernel", n)]["median_s"]), size(new), size(found[("tmm 1.0 kernel", n)])) for (e, n), new in found.items() if e == "spectrum"]
    return table(("Layers", "``spectrum`` (ms)", "kernel of 1.0 (ms)", "Memory (MB)", "Memory of 1.0 (MB)"), rows)


def others(data):
    rows = [(r["engine"], r["layers"], f"{r['angles']} x {r['wavelengths']}", ms(r["median_s"])) for r in data["rows"] if r["group"] in ("one call", "other")]
    return table(("Task", "Layers", "Angles x wavelengths", "Time (ms)"), rows)


def competitors(data):
    rows = [(r["engine"], r["layers"], ms(r["median_s"]), f"{r['compile_s']:.1f}" if "compile_s" in r else "", f"{r['max_difference']:.0e}" if "max_difference" in r else "") for r in data["rows"]]
    return table(("Program", "Layers", "Time (ms)", "Compilation (s)", "Largest difference to tmmax"), rows)


def deep(data):
    """Two engines per case; results from before the option was in the library call the pairs ``tree``."""
    found = {(r.get("group", "forward"), r["layers"], r["wavelengths"], "scan" if r["engine"] == "scan" else "pairs"): r["median_s"] for r in data["rows"]}
    ratio = lambda x: f"{x:.0f}" if x >= 10 else f"{x:.2g}"
    rows = [
        (task, n, w, ms(t), ms(found[task, n, w, "pairs"]), ratio(t / found[task, n, w, "pairs"])) for (task, n, w, e), t in found.items() if e == "scan"
    ]
    return table(("Task", "Layers", "Wavelengths", "``scan`` (ms)", "``associative`` (ms)", "Ratio"), rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted((HERE / "results").glob("*.json")):
        data = json.loads(path.read_text())
        parts = [describe(data["environment"]), ""]
        if "grid" in data:
            parts += [f"{data['grid'][0]} angles and {data['grid'][1]} wavelengths, s polarization.", "", competitors(data)]
        elif path.stem.startswith("deep_stacks"):
            parts += [deep(data)]
        elif any(r.get("group") == "forward" for r in data["rows"]):
            parts += [forward(data), "Gradient of the sum of R with respect to all thicknesses, 20 angles and 20 wavelengths:", "", gradient(data), others(data)]
        else:
            continue
        (OUT / f"{path.stem}.rst").write_text("\n".join(parts), encoding="utf-8", newline="\n")
        print(path.stem)


if __name__ == "__main__":
    main()
