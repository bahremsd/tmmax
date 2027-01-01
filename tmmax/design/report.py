"""Tables of a finished design (host side)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..manufacturing import SpectrumObservable, layer_sensitivity_ranking, thickness_jacobian
from ..materials import resolve_nk
from ..stack import Stack
from .merits import merit, merit_per_target
from .notation import quarter_waves
from .targets import TargetSet

__all__ = ["DesignReport", "LayerTable", "design_report", "format_report", "layer_table"]


class LayerTable(NamedTuple):
    """One row per layer."""

    names: tuple[str, ...]
    thickness: np.ndarray  # metres
    optical_thickness: np.ndarray  # Re(n) d in metres
    qwot: np.ndarray  # quarter waves at the design wavelength and angle
    order: str  # "deposition": from the exit medium outwards; "stack": from the incidence medium


class DesignReport(NamedTuple):
    """What a coating engineer asks for."""

    table: LayerTable
    media: tuple[str, str]  # incidence and exit medium
    wavelength0: float
    n_layers: int
    total_thickness: float
    total_optical_thickness: float
    thinnest: tuple[int, float]  # row of the table and thickness
    merit_total: float | None
    merit_per_target: tuple[tuple[str, float], ...]
    ranking: np.ndarray | None  # rows of the table, most sensitive layer first


def _name(material, number):
    meta = getattr(material, "meta", None)
    if meta is not None and meta.name == "constant":
        k = float(material.k)
        return f"n={float(material.n):.4g}" + (f"+{k:.4g}i" if k else "")
    return meta.name if meta is not None and meta.name else f"material {number}"


def layer_table(stack: Stack, wavelength0, *, names=None, angle=0.0, order: str = "deposition") -> LayerTable:
    """Layers in deposition order (the layer next to the exit medium first) or in ``"stack"`` order. ``names`` go with ``stack.materials``."""
    if order not in ("deposition", "stack"):
        raise ValueError(f"order must be 'deposition' or 'stack', got {order!r}")
    names = [_name(m, i) for i, m in enumerate(stack.materials)] if names is None else list(names)
    layout = np.asarray(stack.layout)[1:-1]
    n = np.asarray(resolve_nk(stack.materials, stack.layout, jnp.atleast_1d(jnp.asarray(wavelength0, float)))[0].real, float)[1:-1]
    d, q = np.asarray(stack.thickness, float), quarter_waves(stack, wavelength0, angle=angle)
    s = slice(None, None, -1 if order == "deposition" else 1)
    return LayerTable(tuple(names[i] for i in layout[s]), d[s], (n * d)[s], q[s], order)


def design_report(stack: Stack, *, wavelength0, tset: TargetSet | None = None, sigma=None, names=None, angle=0.0, order="deposition") -> DesignReport:
    """Numbers of a design. With ``tset`` also the merit; with ``sigma`` (metres) also the order of the most critical layers."""
    table = layer_table(stack, wavelength0, names=names, angle=angle, order=order)
    names = [_name(m, i) for i, m in enumerate(stack.materials)] if names is None else list(names)
    ranking = None
    if sigma is not None:
        wl = tset.wavelengths if tset is not None else jnp.asarray([wavelength0], float)
        th = tset.angles if tset is not None else jnp.asarray([angle], float)
        jac = thickness_jacobian(SpectrumObservable(stack, wl, th, "u"), stack.thickness).R
        ranking = np.asarray(layer_sensitivity_ranking(jac, sigma).order)
        ranking = stack.n_layers - 1 - ranking if order == "deposition" else ranking
    thin = int(np.argmin(table.thickness)) if table.thickness.size else -1
    layout = np.asarray(stack.layout)
    parts = () if tset is None else tuple((t.name, float(m)) for t, m in zip(tset.targets, merit_per_target(stack, tset)))
    return DesignReport(
        table,
        (names[layout[0]], names[layout[-1]]),
        float(wavelength0),
        stack.n_layers,
        float(table.thickness.sum()),
        float(table.optical_thickness.sum()),
        (thin, float(table.thickness[thin]) if thin >= 0 else 0.0),
        None if tset is None else float(merit(stack, tset)),
        parts,
        ranking,
    )


def format_report(report: DesignReport, *, fmt: str = "text") -> str:
    """``"text"`` or ``"markdown"``."""
    if fmt not in ("text", "markdown"):
        raise ValueError(f"fmt must be 'text' or 'markdown', got {fmt!r}")
    t = report.table
    head = ["no", "material", "d (nm)", "n d (nm)", f"QWOT @ {report.wavelength0 * 1e9:.6g} nm"]
    rows = [
        [str(i + 1), n, f"{d * 1e9:.3f}", f"{o * 1e9:.2f}", f"{q:.4f}"]
        for i, (n, d, o, q) in enumerate(zip(t.names, t.thickness, t.optical_thickness, t.qwot))
    ]
    start = "layer 1 is deposited first, next to the exit medium" if t.order == "deposition" else "layer 1 is next to the incidence medium"
    lines = [f"{report.media[0]} | {report.n_layers} layers | {report.media[1]}; {start}", ""]
    if fmt == "markdown":
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)]
    else:
        width = [max(len(r[c]) for r in [head, *rows]) for c in range(len(head))]
        lines += ["  ".join(c.rjust(w) if i != 1 else c.ljust(w) for i, (c, w) in enumerate(zip(r, width))) for r in [head, *rows]]
    lines += ["", f"total thickness {report.total_thickness * 1e9:.1f} nm, optical {report.total_optical_thickness * 1e9:.1f} nm"]
    if report.n_layers:
        lines.append(f"thinnest layer: no {report.thinnest[0] + 1}, {report.thinnest[1] * 1e9:.2f} nm")
    if report.merit_total is not None:
        lines.append(f"merit {report.merit_total:.5g}")
        lines += [f"  {name}: {value:.5g}" for name, value in report.merit_per_target]
    if report.ranking is not None:
        lines.append("most critical layers: " + ", ".join(str(i + 1) for i in report.ranking[:5]))
    return "\n".join(lines)
