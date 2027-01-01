"""Measured spectra: one container and a plain CSV format whose header names every unit."""

from __future__ import annotations

import csv
import dataclasses
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import units

__all__ = ["Measurement", "as_grid", "make_measurement", "read_csv", "select", "write_csv"]

_WL = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "eV": lambda e: units.HC_EV_M / e,
    "cm-1": lambda v: 1 / (100 * v),
}
_ANGLE = {"rad": 1.0, "deg": np.pi / 180}
_VALUE = {"1": 1.0, "%": 0.01}
QUANTITIES = ("R", "T", "A", "psi_delta")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["wavelength", "angle", "y", "sigma"],
    meta_fields=["quantity", "polarization", "layout", "meta"],
)
@dataclass(frozen=True, eq=False)
class Measurement:
    """One measured data set in SI units (metres, radians, fractions). Build it with :func:`make_measurement`."""

    wavelength: Array  # (n_points,) paired, (n_wl,) grid
    angle: Array  # (n_points,) paired, (n_angles,) grid
    y: Array  # (n_points,) or (n_angles, n_wl); "psi_delta" has a leading axis [psi, delta] in radians
    sigma: Array  # standard deviation, same shape as y
    quantity: str = "T"
    polarization: str = "u"
    layout: str = "paired"
    meta: tuple = ()  # ((key, value), ...)


def make_measurement(wavelength, angle, y, sigma, *, quantity="T", polarization="u", layout="paired", meta=()) -> Measurement:
    """Check, sort by angle and wavelength, and build a :class:`Measurement` (host side)."""
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}, got {quantity!r}")
    if polarization not in ("s", "p", "u"):
        raise ValueError(f"polarization must be 's', 'p' or 'u', got {polarization!r}")
    if layout not in ("paired", "grid"):
        raise ValueError(f"layout must be 'paired' or 'grid', got {layout!r}")
    wl, angle, y = (np.atleast_1d(np.asarray(x, float)) for x in (wavelength, angle, y))
    if wl.size == 0:
        raise ValueError("the measurement is empty")
    if layout == "paired":
        angle = np.broadcast_to(angle, wl.shape)
    shape = wl.shape if layout == "paired" else (angle.size, wl.size)
    shape = (2, *shape) if quantity == "psi_delta" else shape
    if y.shape != shape:
        raise ValueError(f"y has shape {y.shape}, expected {shape} for layout {layout!r} and quantity {quantity!r}")
    sigma = np.broadcast_to(np.asarray(sigma, float), shape)
    for name, x in (("wavelength", wl), ("angle", angle), ("y", y), ("sigma", sigma)):
        if not np.isfinite(x).all():
            raise ValueError(f"{name} contains NaN or infinity")
    if (wl <= 0).any() or (sigma <= 0).any():
        raise ValueError("wavelengths and sigma must be positive")
    if layout == "paired":
        order = np.lexsort((wl, angle))
        wl, angle, y, sigma = wl[order], angle[order], y[..., order], sigma[..., order]
        if wl.size > 1 and ((np.diff(wl) == 0) & (np.diff(angle) == 0)).any():
            raise ValueError("two rows have the same wavelength and angle")
    else:
        i, j = np.argsort(angle), np.argsort(wl)
        wl, angle, y, sigma = wl[j], angle[i], y[..., i, :][..., j], sigma[..., i, :][..., j]
    arrays = (jnp.asarray(x) for x in (wl, angle, y, sigma))
    return Measurement(*arrays, quantity, polarization, layout, tuple(meta))  # type: ignore[arg-type, call-arg]


def _header(cell, where):
    name, _, unit = cell.strip().partition("[")
    if not unit.endswith("]"):
        raise ValueError(f"{where}: column {cell.strip()!r} has no unit; write for example 'wavelength[nm]' or 'T[%]'")
    return name.strip(), unit[:-1].strip()


def _to_si(name, unit, values, where):
    base = name.removeprefix("sigma_")
    table = _WL if base == "wavelength" else _ANGLE if base in ("angle", "psi", "delta") else _VALUE
    if unit not in table:
        raise ValueError(f"{where}: unknown unit {unit!r} for column {name!r}; choose from {list(table)}")
    factor = table[unit]
    return factor(values) if callable(factor) else values * factor


def read_csv(
    path,
    *,
    quantity=None,
    polarization=None,
    sigma=None,
    sigma_rel=None,
    sigma_floor=0.0,
    angle=None,
    encoding="utf-8-sig",
) -> Measurement:
    """Read a file with a header such as ``wavelength[nm],angle[deg],T[%],sigma_T[%]``.

    Units come from the header and are never guessed. Lines ``# key: value`` go into ``meta``. Commas, semicolons and tabs separate
    columns. Without an angle column pass ``angle`` in radians; without a sigma column pass ``sigma`` (absolute) or ``sigma_rel``
    with ``sigma_floor``.
    """
    path = Path(path)
    lines = path.read_text(encoding=encoding).splitlines()
    meta, rows = [("source", path.name)], []
    for number, line in enumerate(lines, 1):
        text = line.strip()
        if text.startswith("#"):
            key, colon, value = text.lstrip("# ").partition(":")
            if colon:
                meta.append((key.strip(), value.strip()))
        elif text:
            rows.append((number, text))
    if not rows:
        raise ValueError(f"{path.name}: the file has no rows")
    head = rows[0][1]
    delimiter = next((c for c in "\t;" if c in head), ",")
    columns = [_header(cell, path.name) for cell in head.split(delimiter)]
    table = np.empty((len(rows) - 1, len(columns)))
    for i, (number, cells) in enumerate((n, next(csv.reader([t], delimiter=delimiter))) for n, t in rows[1:]):
        if len(cells) != len(columns):
            raise ValueError(f"{path.name} line {number}: {len(cells)} cells for {len(columns)} columns")
        try:
            table[i] = [float(c) for c in cells]
        except ValueError:
            hint = "; use a decimal point, not a comma" if any("," in c for c in cells) else ""
            raise ValueError(f"{path.name} line {number}: cannot read {cells}{hint}") from None
        if not np.isfinite(table[i]).all():
            raise ValueError(f"{path.name} line {number}: NaN or infinity")
    data = {name: _to_si(name, unit, table[:, i], path.name) for i, (name, unit) in enumerate(columns)}
    if "wavelength" not in data:
        raise ValueError(f"{path.name}: no 'wavelength[...]' column")
    if "angle" not in data and angle is None:
        raise ValueError(f"{path.name}: no 'angle[...]' column; pass angle=... in radians")
    found = [q for q in ("R", "T", "A") if q in data] + (["psi_delta"] if {"psi", "delta"} <= data.keys() else [])
    quantity = quantity or (found[0] if len(found) == 1 else None)
    if quantity not in found:
        raise ValueError(f"{path.name}: choose quantity= from the columns of the file: {found}")
    names = ("psi", "delta") if quantity == "psi_delta" else (quantity,)
    y = np.stack([data[n] for n in names])
    if all(f"sigma_{n}" in data for n in names):
        err = np.stack([data[f"sigma_{n}"] for n in names])
    elif sigma is not None or sigma_rel is not None:
        err = np.hypot(sigma or 0.0, np.hypot((sigma_rel or 0.0) * np.abs(y), sigma_floor))
    else:
        raise ValueError(f"{path.name}: no 'sigma_{names[0]}[...]' column; pass sigma=... or sigma_rel=...")
    if quantity != "psi_delta":
        y, err = y[0], err[0]
    declared = dict(meta).get("polarization")
    return make_measurement(
        data["wavelength"],
        data.get("angle", angle),
        y,
        err,
        quantity=quantity,
        polarization=polarization or declared or "u",
        meta=meta,
    )


def _flat(m):
    """Columns of a measurement as ``(wavelength, angle, y (channels, n), sigma)``."""
    wl, angle, y, sigma = (np.asarray(x, float) for x in (m.wavelength, m.angle, m.y, m.sigma))
    if m.layout == "grid":
        wl, angle = np.tile(wl, angle.size), np.repeat(angle, wl.size)
    channels = 2 if m.quantity == "psi_delta" else 1
    return wl, angle, y.reshape(channels, -1), sigma.reshape(channels, -1)


def write_csv(path, m: Measurement, *, wavelength_unit="nm", angle_unit="deg", value_unit="1") -> None:
    """Write the format of :func:`read_csv`. ``wavelength_unit="m"`` and ``angle_unit="rad"`` keep every bit."""
    wl, angle, y, sigma = _flat(m)
    if callable(_WL[wavelength_unit]):
        wl_out = _WL[wavelength_unit](wl)  # type: ignore[operator]  # eV and cm-1 are their own inverse
    else:
        wl_out = wl / _WL[wavelength_unit]
    names = ("psi", "delta") if m.quantity == "psi_delta" else (m.quantity,)
    unit = angle_unit if m.quantity == "psi_delta" else value_unit
    factor = (_ANGLE if m.quantity == "psi_delta" else _VALUE)[unit]
    header = [f"wavelength[{wavelength_unit}]", f"angle[{angle_unit}]", *(f"{n}[{unit}]" for n in names), *(f"sigma_{n}[{unit}]" for n in names)]
    lines = [f"# {k}: {v}" for k, v in m.meta if k not in ("source", "polarization")] + [f"# polarization: {m.polarization}"]
    lines.append(",".join(header))
    for row in zip(wl_out, angle / _ANGLE[angle_unit], *(y / factor), *(sigma / factor)):
        lines.append(",".join(repr(float(v)) for v in row))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def select(m: Measurement, *, wavelength_range=None, angle=None, atol: float = 1e-9) -> Measurement:
    """Keep a wavelength range ``(low, high)`` in metres and, if given, the angles close to ``angle`` in radians."""
    wl, angles = np.asarray(m.wavelength, float), np.asarray(m.angle, float)
    lo, hi = wavelength_range or (0.0, np.inf)
    keep_wl = (wl >= lo) & (wl <= hi)
    keep_angle = np.ones(angles.shape, bool)
    if angle is not None:
        keep_angle = (np.abs(angles[:, None] - np.atleast_1d(angle)) <= atol).any(1)
    if m.layout == "paired":
        keep = keep_wl & keep_angle
        parts = m.wavelength[keep], m.angle[keep], m.y[..., keep], m.sigma[..., keep]
    else:
        cut = lambda x: x[..., keep_angle, :][..., keep_wl]  # noqa: E731
        parts = m.wavelength[keep_wl], m.angle[keep_angle], cut(m.y), cut(m.sigma)
    if parts[0].size == 0 or parts[1].size == 0:
        raise ValueError("no point is left after select()")
    return dataclasses.replace(m, wavelength=parts[0], angle=parts[1], y=parts[2], sigma=parts[3])


def as_grid(m: Measurement) -> Measurement:
    """Paired points that fill a complete (angle, wavelength) rectangle, as a grid. Raises if points are missing."""
    if m.layout == "grid":
        return m
    wl, angle, y, sigma = _flat(m)
    grid_wl, grid_angle = np.unique(wl), np.unique(angle)
    if grid_wl.size * grid_angle.size != wl.size:
        raise ValueError(f"{wl.size} points do not fill {grid_angle.size} angles x {grid_wl.size} wavelengths")
    order = np.lexsort((wl, angle))
    shape = (2, grid_angle.size, grid_wl.size) if m.quantity == "psi_delta" else (grid_angle.size, grid_wl.size)
    return dataclasses.replace(
        m,
        wavelength=jnp.asarray(grid_wl),
        angle=jnp.asarray(grid_angle),
        y=jnp.asarray(y[:, order].reshape(shape)),
        sigma=jnp.asarray(sigma[:, order].reshape(shape)),
        layout="grid",
    )
