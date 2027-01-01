"""``tmmax run | validate | template | info | guide``. Exit code 0: fine, 1: a problem in the file or the calculation, 2: wrong command line."""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Sequence

__all__ = ["main"]

TEMPLATE = """\
tmmax_stack: 1
name: Anti-reflection coating on glass
units: {length: nm, wavelength: nm, angle: deg}
incident: Air
layers:                                        # from the side of the light
  - {material: MgF2_Dodge1984_o, thickness: 99.6}
  - {material: 1.52, thickness: 1.0e+6, incoherent: true}      # 1 mm of glass, no interference
exit: Air
sweep:
  wavelength: {start: 400, stop: 800, num: 81}                 # or a list: [450, 550, 650]
  angle: [0, 30, 60]
  polarization: [s, p]                                         # s, p or u (unpolarized)
outputs: [R, T, A]
"""


def _run(args) -> int:
    from ..io import stackfile

    spec = stackfile.load_stack(args.file)
    import jax

    if args.x64:
        jax.config.update("jax_enable_x64", True)
    import numpy as np

    from .. import __version__
    from ..api import make_stack, spectrum
    from ..validate import check_inputs

    stack = make_stack(**stackfile.to_make_stack_args(spec))
    wl, angles = (np.array(g) for g in stackfile.grids_si(spec))
    check_inputs(stack, wl, angles)
    results = [(p, spectrum(stack, wl, angles, polarization=p)) for p in spec.polarization]
    shown_wl = np.array(wl) / stackfile.LENGTH[spec.wavelength_unit]
    shown_angle = np.array(angles) / stackfile.ANGLE[spec.angle_unit]
    out = sys.stdout if args.out is None else open(args.out, "w", encoding="utf-8", newline="")
    try:
        if not args.no_header:
            out.write(f"# tmmax {__version__}, {spec.name or args.file}, sha256 {stackfile.stack_sha256(args.file)}\n")
        table = csv.writer(out, lineterminator="\n")
        table.writerow([f"wavelength_{spec.wavelength_unit}", f"angle_{spec.angle_unit}", "polarization", *spec.outputs])
        for pol, s in results:
            columns = [np.asarray(getattr(s, name)) for name in spec.outputs]
            for i, a in enumerate(shown_angle):
                for j, w in enumerate(shown_wl):
                    table.writerow(
                        [f"{w:.10g}", f"{a:.10g}", pol, *(repr(c[i, j].item()) if c.dtype == np.float64 else f"{c[i, j]:.9g}" for c in columns)]
                    )
    finally:
        if args.out is not None:
            out.close()
            print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _validate(args) -> int:
    from ..io import stackfile

    bad = 0
    for name in args.files:
        try:
            problems = stackfile.validate_stack(stackfile.read_data(name))
        except (OSError, stackfile.StackFileError) as error:
            problems = [str(error)]
        bad += bool(problems)
        print(f"{name}: " + ("ok" if not problems else f"{len(problems)} problem(s)"))
        for p in problems:
            print("  " + p)
    return int(bad > 0)


def _template(args) -> int:
    if args.out is None:
        sys.stdout.write(TEMPLATE)
    else:
        with open(args.out, "x", encoding="utf-8", newline="\n") as f:
            f.write(TEMPLATE)
    return 0


def _info(args) -> int:
    if args.material:
        from ..io import describe

        for name in args.material:
            print(describe(name), end="\n\n")
        return 0
    from .. import show_versions
    from ..io import list_materials

    show_versions()
    print(f"materials: {len(list_materials())} (tmmax info NAME prints one)")
    return 0


def _guide(args) -> int:
    from pathlib import Path

    folder = Path(__file__).parents[1] / ".agents" / "skills" / "tmmax"
    topics = {"start": folder / "SKILL.md"} | {p.stem: p for p in sorted((folder / "references").glob("*.md"))}
    if args.topic not in topics:
        raise ValueError(f"no guide {args.topic!r}; there are {', '.join(topics)}")
    text = topics[args.topic].read_text(encoding="utf-8")
    if args.find:
        section, hits = "", []
        for line in text.splitlines():
            section = line if line.startswith("#") else section
            if args.find.lower() in line.lower():
                hits += [line] if line == section else [f"{section.lstrip('# ')}: {line}"]
        if not hits:
            raise ValueError(f"{args.find!r} is not in the guide {args.topic!r}")
        text = "\n".join(hits) + "\n"
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:  # a pipe on Windows may use a code page without all letters
        reconfigure(errors="replace")
    sys.stdout.write(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from .. import __version__

    parser = argparse.ArgumentParser(prog="tmmax", description="Optics of thin-film stacks.")
    parser.add_argument("--version", action="version", version=f"tmmax {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="compute R, T and A of a stack file and write a CSV table")
    run.add_argument("file")
    run.add_argument("-o", "--out", help="CSV file; default: standard output")
    run.add_argument("--x64", action="store_true", help="double precision")
    run.add_argument("--no-header", action="store_true", help="leave out the comment line with version and checksum")
    run.set_defaults(do=_run)
    check = commands.add_parser("validate", help="check stack files")
    check.add_argument("files", nargs="+")
    check.set_defaults(do=_validate)
    template = commands.add_parser("template", help="print an example of a stack file")
    template.add_argument("-o", "--out")
    template.set_defaults(do=_template)
    info = commands.add_parser("info", help="versions, or the source of materials")
    info.add_argument("material", nargs="*")
    info.set_defaults(do=_info)
    guide = commands.add_parser("guide", help="how to write code with tmmax, for people and for coding agents")
    guide.add_argument("topic", nargs="?", default="start", help="start (default), recipes, materials, material_table or api")
    guide.add_argument("--find", metavar="TEXT", help="print only the lines with this text")
    guide.set_defaults(do=_guide)
    args = parser.parse_args(argv)
    try:
        return args.do(args)
    except BrokenPipeError:
        return 0
    except (OSError, ValueError, ImportError, KeyError) as error:
        print(f"tmmax: {error}", file=sys.stderr)
        return 1
