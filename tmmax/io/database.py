"""User materials and lab libraries.

A library is a folder with ``numpy/<name>.npy`` (``(3, M)``, wavelength in micrometres), ``csv/<name>.csv``
and ``meta/<name>.json``. One JSON per material keeps shared (git) libraries free of merge conflicts.
Names are looked up in this order: built-in, the explicit ``database=``, the user folder.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import units
from ..materials.construct import from_arrays
from ..materials.types import Tabulated
from ..materials.validate import validate_table
from .builtin import builtin_root, load_builtin, load_library_table
from .paths import RII_PREFIX, check_name, library_npy, user_data_dir

__all__ = ["MaterialLibrary", "from_file", "load_material", "open_library", "save_user_material"]


@dataclass(frozen=True)
class MaterialLibrary:
    """An explicit, immutable handle to a library folder."""

    path: Path
    names: tuple[str, ...]


def open_library(path) -> MaterialLibrary:
    """List the materials of a library folder."""
    root = Path(path).expanduser()
    if not (root / "numpy").is_dir():
        raise FileNotFoundError(f"{root} is not a material library: it has no 'numpy' folder")
    return MaterialLibrary(root, tuple(sorted(p.stem for p in (root / "numpy").glob("*.npy"))))


def _root(database) -> Path:
    if database is None:
        return user_data_dir()
    return database.path if isinstance(database, MaterialLibrary) else Path(database).expanduser()


def _raise_on_errors(name, table, allow_gain):
    errors = [i for i in validate_table(*table, name=name, allow_gain=allow_gain) if i.severity == "error"]
    if errors:
        raise ValueError(f"material {name!r} is not valid: " + "; ".join(f"{i.check}: {i.detail}" for i in errors))


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def save_user_material(material: Tabulated, name: str, *, overwrite: bool = False, database=None) -> Path:
    """Store a tabulated material in the user folder (or in ``database``) and return the ``.npy`` path.

    The table is validated first. Built-in names are refused; an existing name needs ``overwrite=True``.
    """
    check_name(name)
    if not isinstance(material, Tabulated):
        raise TypeError(f"only Tabulated materials can be saved, got {type(material).__name__}")
    root = _root(database)
    target = library_npy(root, name)
    if builtin_root(name):
        raise ValueError(f"{name!r} is a built-in material; choose another name")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
    dtype = np.asarray(material.n).dtype
    table = np.stack([np.asarray(material.wavelength_m, float) / units.um, material.n, material.k]).astype(dtype)
    meta = material.meta
    _raise_on_errors(name, table, meta.allow_gain)

    npy = io.BytesIO()
    np.save(npy, table)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["wavelength_in_um", "n", "k"])
    writer.writerows([repr(float(x)) for x in row] for row in table.T)
    record = {
        "source": meta.source,
        "doi": meta.doi,
        "url": "",
        "licence": "unknown",
        "method": meta.method,
        "table_range_um": [float(table[0, 0]), float(table[0, -1])],
        "n_points": int(table.shape[1]),
        "dtype": str(dtype),
        "temperature_K": meta.temperature_K,
        "allow_gain": meta.allow_gain,
        "sha256_npy": hashlib.sha256(npy.getvalue()).hexdigest(),
        "flags": list(meta.flags),
    }
    _write_atomic(root / "csv" / f"{name}.csv", text.getvalue().encode())
    _write_atomic(root / "meta" / f"{name}.json", json.dumps(record, indent=2).encode())
    _write_atomic(target, npy.getvalue())  # last: a material exists once its table does
    return target


def load_material(name: str, *, database=None):
    """Find a material by name: built-in, then ``database``, then the user folder.

    ``"ref.info-[shelf, book, page]"`` reads refractiveindex.info. An unknown name raises ``LookupError``.
    """
    if isinstance(name, str) and name.startswith(RII_PREFIX):
        from .rii import load_rii

        return load_rii(name)
    check_name(name)
    roots = ([_root(database)] if database is not None else []) + [user_data_dir()]
    if builtin_root(name):
        for root in roots:
            if library_npy(root, name).exists():
                warnings.warn(f"{name!r} in {root} is shadowed by the built-in material", UserWarning, stacklevel=3)
        return load_builtin(name)
    for root in roots:
        if library_npy(root, name).exists():
            return load_library_table(name, root)
    raise LookupError(f"no material named {name!r}")


def from_file(path, *, unit: str, columns=("wl", "n", "k"), delimiter: str | None = None, name=None) -> Tabulated:
    """Read a text table (one header line at most) into a validated ``Tabulated`` material.

    ``columns`` names the file's columns in order; ``"wl"`` and ``"n"`` are required, ``"k"`` is optional
    and any other name is ignored.
    """
    path = Path(path)
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and ln.lstrip()[0] != "#"]
    if delimiter is None:
        delimiter = next((c for c in ("\t", ";", ",") if c in lines[-1]), None)
    rows = [ln.split(delimiter) for ln in lines]
    try:
        [float(x) for x in rows[0]]
    except ValueError:
        rows = rows[1:]
    data = np.array([[float(x) for x in row] for row in rows]).T
    wl, n = data[columns.index("wl")], data[columns.index("n")]
    k = data[columns.index("k")] if "k" in columns else np.zeros_like(n)
    name = name or path.stem
    material = from_arrays(wl, n, k, unit=unit, name=name)  # type: ignore[arg-type]
    table = np.stack([np.asarray(material.wavelength_m, float) / units.um, material.n, material.k])
    _raise_on_errors(name, table, False)
    return material
