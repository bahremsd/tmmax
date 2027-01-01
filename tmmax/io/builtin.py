"""Load the built-in tables as ``Tabulated`` materials with the bits the 1.x solver uses."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import jax.numpy as jnp

from .. import nk_data_dir
from .._tables import _file_key, _padded_stack
from ..materials.models import Sellmeier
from ..materials.types import MaterialMeta, Tabulated

__all__ = ["PACK_DIR", "builtin_names", "builtin_root", "load_builtin", "load_library_table"]

PACK_DIR = str(Path(__file__).resolve().parents[1] / "materials" / "data")  # the named materials added in 2.0 (MAT-07, MAT-08)


@lru_cache(maxsize=8)
def _provenance(path: str, mtime_ns: int) -> dict:
    del mtime_ns  # part of the key only
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _record(root: str, name: str) -> dict:
    """Metadata of one material: ``meta/<name>.json`` of a library or the built-in ``provenance.json``."""
    single = Path(root) / "meta" / f"{name}.json"
    if single.exists():
        return _provenance(str(single), single.stat().st_mtime_ns)
    shared = Path(root) / "provenance.json"
    if shared.exists():
        return _provenance(str(shared), shared.stat().st_mtime_ns).get(name, {})
    return {}


def builtin_root(name: str) -> str | None:
    """Folder that holds the packaged material ``name``: the 1.x database first, then the named pack."""
    return next((root for root in (nk_data_dir, PACK_DIR) if (Path(root) / "numpy" / f"{name}.npy").exists()), None)


def builtin_names() -> tuple[str, ...]:
    """Names of the packaged materials, sorted."""
    return tuple(sorted({p.stem for root in (nk_data_dir, PACK_DIR) for p in (Path(root) / "numpy").glob("*.npy")}))


def load_library_table(name: str, root, *, meta: MaterialMeta | None = None) -> Tabulated:
    """Read ``<root>/numpy/<name>.npy`` (``(3, M)``, micrometres) into a ``Tabulated`` material.

    The table goes through the same cached reader as ``tmmax.data.create_data``, so the numbers are
    bit-identical to the legacy path in float32 and in float64.
    """
    table = _padded_stack((_file_key(name, str(root)),), jnp.result_type(float).name)[0]
    if meta is None:
        record = _record(str(root), name)
        meta = MaterialMeta(
            name=name,
            source=record.get("source") or "",
            doi=record.get("doi") or "",
            method=record.get("method") or "",
            wl_min_m=float(table[0, 0]),
            wl_max_m=float(table[0, -1]),
            temperature_K=record.get("temperature_K"),
            allow_gain=bool(record.get("allow_gain", False)),
            flags=tuple(record.get("flags") or ()),
            provenance=tuple(record.get("provenance") or ()),
        )
    return Tabulated(jnp.asarray(table[0]), jnp.asarray(table[1]), jnp.asarray(table[2]), meta=meta)


def load_builtin(name: str, *, meta: MaterialMeta | None = None):
    """A packaged material by name, for example ``load_builtin("Si_Green2008")``.

    Data that a paper gives as a Sellmeier formula come back as a ``Sellmeier`` model, everything else as a table.
    """
    root = builtin_root(name)
    table = load_library_table(name, root or nk_data_dir, meta=meta)
    model = _record(root, name).get("sellmeier") if root == PACK_DIR else None
    if model is None:
        return table
    return Sellmeier(b=jnp.asarray(model["b"]), c_um2=jnp.asarray(model["c_um2"]), offset=jnp.asarray(model["offset"]), meta=table.meta)
