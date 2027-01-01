"""Write the generated parts of the guide for coding agents: ``python tools/build_agent_docs.py``.

``tmmax/.agents/skills/tmmax/references/api.md`` lists all public functions and ``material_table.md`` all packaged materials. Both come from the code, and
``tests/test_agent_docs.py`` fails when they are out of date. Modules and their order come from the pages in ``docs/source/api``.
"""

from __future__ import annotations

import enum
import importlib
import inspect
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "tmmax" / ".agents" / "skills" / "tmmax" / "references"
KERNELS = ("tmmax.angle", "tmmax.cascaded_matmul", "tmmax.fresnel", "tmmax.reflect_transmit", "tmmax.wavevector")
PAGES = ("high_level", "materials", "applications", "design", "layers", "plotting", "compat", "core", "experimental", "legacy")
HEAD = """# All public names of tmmax

Made from the code by `tools/build_agent_docs.py`; do not edit. Search in this file, do not read it from top to bottom:

    grep -n "cone" api.md

`name(arguments)`: first sentence of the docstring. `...` stands for a default that is an object. `help(name)` shows units, shapes and details.
Import from the module in the heading. Not in this list means: it does not exist. Only the kernels of version 1.0 are left out (`tmmax.angle`,
`tmmax.cascaded_matmul`, `tmmax.fresnel`, `tmmax.reflect_transmit`, `tmmax.wavevector`); new code does not need them.
"""
TABLE_HEAD = """# Packaged materials

Made from the data by `tools/build_agent_docs.py`; do not edit. Use the name as a string in `make_stack`. n and k are given at 550 nm.
"absorbs" means that a plate of 1 mm takes more than 10 % of the light somewhere between 400 and 750 nm although the material looks transparent: fine as a thin film,
wrong as a thick substrate. Names without an author belong to version 1.0 and keep their numbers; prefer the names with author and year.

| name | range (µm) | n + ik at 550 nm | notes |
|---|---|---|---|
"""


def default_text(value) -> str:
    if value is None or isinstance(value, (bool, int, float, complex, str)) and not isinstance(value, enum.Enum):
        return repr(value)
    if isinstance(value, tuple) and all(default_text(v) != "..." for v in value):
        return "(" + ", ".join(map(default_text, value)) + ("," if len(value) == 1 else "") + ")"
    return "..."


def arguments(obj) -> str:
    """Argument names and simple defaults. Annotations are left out: their text changes between versions of Python."""
    try:
        parameters = list(inspect.signature(obj).parameters.values())
    except (TypeError, ValueError):
        return ""
    out, star = [], False
    for p in parameters:
        if p.kind is p.VAR_POSITIONAL:
            out, star = [*out, "*" + p.name], True
            continue
        if p.kind is p.VAR_KEYWORD:
            out.append("**" + p.name)
            continue
        if p.kind is p.KEYWORD_ONLY and not star:
            out, star = [*out, "*"], True
        out.append(p.name if p.default is p.empty else f"{p.name}={default_text(p.default)}")
    return "(" + ", ".join(out) + ")"


def first_sentence(obj) -> str:
    text = " ".join((inspect.getdoc(obj) or "").split("\n\n")[0].split())
    text = re.sub(r":\w+:`~?([^`<]+?)(?: <[^>]*>)?`", lambda m: "`" + m[1].split(".")[-1] + "`", text).replace("``", "`")
    return re.split(r"(?<=[^.\d])\.\s", text + " ", maxsplit=1)[0].strip().rstrip(".:")


def public_names(module) -> list[str]:
    listed = getattr(module, "__all__", None)
    if listed is None:
        listed = [n for n, o in vars(module).items() if not n.startswith("_") and getattr(o, "__module__", None) == module.__name__]
    return sorted((n for n in listed if not inspect.ismodule(getattr(module, n))), key=str.lower)


def modules() -> list[str]:
    pages = ROOT / "docs" / "source" / "api"
    found = [m for page in PAGES for m in re.findall(r"automodule:: (\S+)", (pages / f"{page}.rst").read_text(encoding="utf-8"))]
    return [m for m in found if m not in KERNELS]


def material_table() -> str:
    """Range, index at 550 nm and warnings of every packaged material."""
    import numpy as np

    from tmmax.io import list_materials, load_builtin
    from tmmax.materials import in_range, nk

    visible, rows = np.linspace(400e-9, 750e-9, 36), []
    for info in list_materials(library="builtin"):
        material = load_builtin(info.name)
        index, known = np.asarray(nk(material, visible)), np.asarray(in_range(material, visible))
        n550, k550 = index[15].real, index[15].imag  # 550 nm
        plate = 1 - np.exp(-4 * np.pi * index.imag[known] / visible[known] * 1e-3)
        notes = [a.rstrip(".") for a in info.advisories]
        if known.any() and plate.max() > 0.1 and np.median(index.imag[known]) < 5e-3:
            notes.append("absorbs")
        shown = "no data" if not known[15] else f"{n550:.3f}" + (f" + {k550:.2g}i" if k550 > 1e-9 else "")
        rows.append(f"| {info.name} | {info.wl_min_m * 1e6:.3g} to {info.wl_max_m * 1e6:.3g} | {shown} | {'; '.join(notes)} |")
    return TABLE_HEAD + "\n".join(rows) + "\n"


def build() -> str:
    parts, seen = [HEAD], {}
    for name in modules():
        module = importlib.import_module(name)
        lines = []
        for n in public_names(module):
            obj = getattr(module, n)
            if seen.setdefault(id(obj), name) != name and callable(obj):
                continue  # listed where it was met first
            if callable(obj):
                lines.append(f"- `{n}{arguments(obj)}`: {first_sentence(obj)}".rstrip(": "))
            else:
                lines.append(f"- `{n}`")
        if lines:
            about = first_sentence(module)
            parts.append(f"\n## {name}\n" + (f"\n{about}.\n" if about else "") + "\n" + "\n".join(lines) + "\n")
    return "".join(parts)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("api.md", build()), ("material_table.md", material_table())):
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {(OUT / name).relative_to(ROOT)}")
