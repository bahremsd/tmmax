"""Save and load designs. The only file of ``tmmax.design`` that touches the disk."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..api import make_stack
from ..materials import Constant, Tabulated
from ..stack import Stack
from .notation import formula_to_stack, stack_to_formula
from .report import DesignReport, format_report

__all__ = ["load_design", "save_design", "write_report"]


def _describe(material, name):
    """JSON form of a material: a database name or a constant index."""
    if name is not None:
        return name
    if isinstance(material, Constant):
        return {"n": float(material.n), "k": float(material.k)}
    if isinstance(material, Tabulated) and material.meta.name:
        return material.meta.name
    raise ValueError(f"cannot save a {type(material).__name__} by value; pass names=[...] with a database name for every material")


def _suffix(path, fmt):
    fmt = (fmt or Path(path).suffix.lstrip(".")).lower()
    if fmt not in ("json", "csv", "txt"):
        raise ValueError(f"unknown design format {fmt!r}; use .json, .csv or .txt (formula)")
    return fmt


def save_design(path, stack: Stack, *, fmt=None, wavelength0=None, names=None, meta=None) -> None:
    """Write a design. ``.json`` keeps everything; ``.csv`` is a layer list for a spreadsheet; ``.txt`` is a formula and needs ``wavelength0``.

    ``names`` gives a database name per entry of ``stack.materials`` (``None`` keeps the default).
    """
    fmt = _suffix(path, fmt)
    names = [None] * len(stack.materials) if names is None else list(names)
    media = [_describe(m, n) for m, n in zip(stack.materials, names)]
    layout, d = np.asarray(stack.layout).tolist(), np.asarray(stack.thickness, float).tolist()
    if fmt == "json":
        body = {
            "format": "tmmax design 1",
            "materials": media,
            "layout": layout,
            "thickness_m": d,
            "incoherent": list(stack.incoherent),
            "wavelength0_m": wavelength0,
            "meta": meta or {},
        }
        text = json.dumps(body, indent=1) + "\n"
    elif fmt == "csv":
        cell = lambda m: m if isinstance(m, str) else repr(complex(m["n"], m["k"]))  # noqa: E731
        flags = stack.incoherent or (False,) * len(d)
        rows = [["material", "thickness_nm", "incoherent"], [cell(media[layout[0]]), "", ""]]
        rows += [[cell(media[i]), repr(x * 1e9), str(int(f))] for i, x, f in zip(layout[1:-1], d, flags)]
        rows.append([cell(media[layout[-1]]), "", ""])
        text = "\n".join(",".join(r) for r in rows) + "\n"
    else:
        if wavelength0 is None:
            raise ValueError("a formula needs wavelength0")
        letters = {i: c for i, c in zip(dict.fromkeys(layout[1:-1]), "ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
        head = {
            "wavelength0_m": wavelength0,
            "incident": media[layout[0]],
            "substrate": media[layout[-1]],
            "symbols": {c: media[i] for i, c in letters.items()},
            "written_from": "incident",
        }
        text = f"# {json.dumps(head)}\n{stack_to_formula(stack, symbols=letters, wavelength0=wavelength0, digits=12)}\n"
    Path(path).write_text(text, encoding="utf-8")


def _material(entry):
    if isinstance(entry, dict):
        return complex(entry["n"], entry["k"])
    return entry


def load_design(path, *, database=None) -> tuple[Stack, dict]:
    """Read a file of :func:`save_design`. Returns the stack and its extra information."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"no such design file: {path}")
    fmt, text = _suffix(path, None), path.read_text(encoding="utf-8-sig")
    if fmt == "json":
        body = json.loads(text)
        media = [_material(m) for m in body["materials"]]
        stack = make_stack([media[i] for i in body["layout"]], body["thickness_m"], incoherent=body["incoherent"] or None, database=database)
        return stack, {"wavelength0": body.get("wavelength0_m"), **body.get("meta", {})}
    if fmt == "csv":
        layers, d, flags = [], [], []
        rows = list(csv.reader(text.splitlines()))[1:]
        for number, row in enumerate(rows, 2):
            try:
                name = row[0].strip()
                layers.append(complex(name) if name[:1] in "(0123456789" else name)
                if 2 < number <= len(rows):  # the first and last row are the outer media
                    d.append(float(row[1]) * 1e-9)
                    flags.append(bool(int(row[2] or 0)) if len(row) > 2 else False)
            except (ValueError, IndexError):
                raise ValueError(f"{path.name} line {number}: cannot read {row}") from None
        return make_stack(layers, d, incoherent=flags if any(flags) else None, database=database), {}
    first, formula = text.strip().split("\n", 1)
    head = json.loads(first.lstrip("# "))
    stack = formula_to_stack(
        formula,
        symbols={k: _material(v) for k, v in head["symbols"].items()},
        wavelength0=head["wavelength0_m"],
        incident=_material(head["incident"]),
        substrate=_material(head["substrate"]),
        written_from=head["written_from"],
        database=database,
    )
    return stack, {"wavelength0": head["wavelength0_m"]}


def write_report(path, report: DesignReport, *, fmt=None) -> None:
    """Write a report as text, or as markdown for ``.md``."""
    Path(path).write_text(format_report(report, fmt=fmt or ("markdown" if Path(path).suffix == ".md" else "text")) + "\n", encoding="utf-8")
