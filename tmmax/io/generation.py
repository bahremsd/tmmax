"""Write generation profiles, layer absorption and lookup tables for other programs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

__all__ = [
    "load_generation",
    "read_lookup_table",
    "save_generation",
    "save_layer_absorption",
    "write_lookup_table",
]

_LENGTH = {"m": 1.0, "cm": 1e-2, "um": 1e-6, "nm": 1e-9}
_RATE = {"m^-3 s^-1": 1.0, "cm^-3 s^-1": 1e6}


def _target(path, overwrite) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    return path


def _unit(table, name, what):
    if name not in table:
        raise ValueError(f"{what} must be one of {sorted(table)}, got {name!r}")
    return table[name]


def save_generation(
    path,
    gen,
    *,
    z_unit="nm",
    rate_unit="cm^-3 s^-1",
    fmt="csv",
    angle_index=0,
    layer_names=None,
    metadata=None,
    overwrite=False,
) -> None:
    """Write ``z, layer_index, rate`` of a ``tmmax.pv.Generation`` with a ``#`` header that states the units."""
    length, density = _unit(_LENGTH, z_unit, "z_unit"), _unit(_RATE, rate_unit, "rate_unit")
    path = _target(path, overwrite)
    z, index = np.asarray(gen.z, float) / length, np.asarray(gen.layer_index)
    rate = np.asarray(gen.rate, float)[angle_index] / density
    header = {"z_unit": z_unit, "rate_unit": rate_unit, "layer_names": list(layer_names or ()), **(metadata or {})}
    if fmt == "npz":
        np.savez(path, z=z, layer_index=index, rate=rate, header=json.dumps(header))
        return
    if fmt != "csv":
        raise ValueError(f"fmt must be 'csv' or 'npz', got {fmt!r}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(f"# {json.dumps(header)}\n")
        writer = csv.writer(handle)
        writer.writerow([f"z [{z_unit}]", "layer_index", f"G [{rate_unit}]"])
        writer.writerows((repr(float(a)), int(b), repr(float(c))) for a, b, c in zip(z, index, rate))


def load_generation(path):
    """Read a file of :func:`save_generation` back in SI units: ``(z, layer_index, rate (1, n_z), header)``."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as data:
            header, z, index, rate = json.loads(str(data["header"])), data["z"], data["layer_index"], data["rate"]
    else:
        first, _, *rows = path.read_text(encoding="utf-8").splitlines()
        header = json.loads(first[2:])
        z, index, rate = np.array([[float(x) for x in row.split(",")] for row in rows]).T
    return z * _LENGTH[header["z_unit"]], index.astype(int), rate[None] * _RATE[header["rate_unit"]], header


def save_layer_absorption(path, absorption, wavelengths, *, layer_names, angle_index=0, overwrite=False) -> None:
    """CSV with the columns ``wavelength_nm, R, T, A_<layer>, ...`` for one angle."""
    A = np.asarray(absorption.A, float)[angle_index]
    if len(layer_names) != A.shape[-1]:
        raise ValueError(f"layer_names needs {A.shape[-1]} names, got {len(layer_names)}")
    R, T = (np.asarray(x, float)[angle_index] for x in (absorption.R, absorption.T))
    with _target(path, overwrite).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["wavelength_nm", "R", "T", *(f"A_{name}" for name in layer_names)])
        for wl, *row in zip(np.asarray(wavelengths, float) * 1e9, R, T, A):
            writer.writerow([repr(float(wl)), *(repr(float(x)) for x in (row[0], row[1], *row[2]))])


def write_lookup_table(path, lut, *, overwrite=False) -> None:
    """NPZ file with every array of a ``tmmax.pv.LUT`` (metres and radians)."""
    arrays = {name: np.asarray(getattr(lut, name)) for name in lut._fields}
    with _target(path, overwrite).open("wb") as handle:
        np.savez(handle, **arrays)  # type: ignore[arg-type]


def read_lookup_table(path) -> dict:
    """The arrays of :func:`write_lookup_table` as a dict."""
    with np.load(path) as data:
        return {name: data[name] for name in data.files}
