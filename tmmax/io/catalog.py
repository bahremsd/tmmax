"""Find a material, read what is known about it, and write it to a file."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np

from .. import nk_data_dir, units
from ..materials.evaluate import nk
from ..materials.index import MaterialInfo, filter_infos, suggest_names
from ..materials.types import MaterialMeta, Tabulated
from .builtin import PACK_DIR, _record, builtin_root
from .database import MaterialLibrary, _write_atomic, load_material
from .paths import RII_PREFIX, user_data_dir
from .rii import DEFAULT_RII_TAG, parse_rii_name, rii_catalog

__all__ = ["describe", "export_material", "list_materials", "search", "suggest"]

#: The meaning of the flags in ``provenance.json`` (docs: "Data limits and advisories").
ADVISORIES = {
    "k_overestimated_visible": "k is far above that of a low-loss film at 400 to 1100 nm",
    "ir_only": "no data in the visible",
    "ends_before_1550nm": "the table ends below 1.55 µm",
    "fuv_oriented_table": "made for the far ultraviolet; check k in the visible",
    "k_missing": "the source gives no absorption, k is set to 0",
    "uniaxial_half": "one polarization direction of a birefringent crystal, used as an isotropic index",
}


def _info(name, root, library) -> MaterialInfo:
    r = _record(str(root), name)
    low, high = r.get("table_range_um") or np.load(Path(root) / "numpy" / f"{name}.npy")[0, [0, -1]]
    flags = tuple(r.get("flags") or ())
    provenance = r.get("provenance") or ("", "")
    return MaterialInfo(
        name,
        library,
        r.get("source") or "",
        r.get("doi") or "",
        r.get("method") or "",
        r.get("licence") or "unknown",
        provenance[1],
        float(low) * units.um,
        float(high) * units.um,
        r.get("temperature_K"),
        flags,
        tuple(ADVISORIES[f] for f in flags if f in ADVISORIES),
        tuple(r.get("tags") or ()),
    )


def _folder(root, library):
    return [_info(p.stem, root, library) for p in sorted((Path(root) / "numpy").glob("*.npy"))]


def list_materials(*, library: str = "all", query: str | None = None, covers_wavelength_m=None, database=None) -> tuple[MaterialInfo, ...]:
    """Built-in materials and those of the user's library (or of ``database``), filtered.

    ``query="pv metal"`` keeps materials whose name, source or tags contain every word. ``covers_wavelength_m`` keeps tables that reach these
    wavelengths. ``library`` is ``"builtin"``, ``"user"`` or ``"all"``.
    """
    own = user_data_dir() if database is None else database.path if isinstance(database, MaterialLibrary) else Path(database)
    infos = [*_folder(nk_data_dir, "builtin"), *_folder(PACK_DIR, "builtin"), *_folder(own, "user")]
    return filter_infos(infos, query=query, covers_wavelength_m=covers_wavelength_m, library=library)


def search(query: str, *, covers_wavelength_m=None, database=None, allow_network: bool | None = None) -> tuple[MaterialInfo, ...]:
    """``list_materials`` plus the pages of refractiveindex.info. Those have no range until a page is loaded.

    The catalogue is left out without a message when it is neither cached nor reachable.
    """
    found = list_materials(query=query, covers_wavelength_m=covers_wavelength_m, database=database)
    if covers_wavelength_m is not None:
        return found
    try:
        entries = rii_catalog(allow_network=allow_network)
    except (OSError, ImportError):
        return found
    pages = (MaterialInfo(f"{RII_PREFIX}[{e.shelf}, {e.book}, {e.page}]", "rii", e.name, license="CC0-1.0", tag=DEFAULT_RII_TAG) for e in entries)
    return found + filter_infos(pages, query=query)


def suggest(name: str, *, n: int = 3) -> tuple[str, ...]:
    """Similar names of built-in and user materials."""
    return suggest_names(name, [i.name for i in list_materials()], n)


def describe(material, *, database=None) -> MaterialInfo:
    """Source, range, licence and warnings of a name or of a material object. Print the result."""
    if isinstance(material, str) and parse_rii_name(material) is None:
        if builtin_root(material):
            return _info(material, builtin_root(material), "builtin")
        found = [i for i in list_materials(library="user", database=database) if i.name == material]
        if not found:
            raise LookupError(f"no material named {material!r}; similar names: {', '.join(suggest(material)) or 'none'}")
        return found[0]
    name = material if isinstance(material, str) else None
    material = load_material(material) if isinstance(material, str) else material
    meta: MaterialMeta = getattr(material, "meta", MaterialMeta())
    known = np.isfinite(meta.wl_max_m)
    rii = bool(meta.provenance)
    return MaterialInfo(
        name or meta.name or type(material).__name__,
        "rii" if rii else "user",
        meta.source,
        meta.doi,
        meta.method,
        meta.provenance[-1] if rii else "",
        meta.provenance[1] if rii else "",
        meta.wl_min_m if known else None,
        meta.wl_max_m if known else None,
        meta.temperature_K,
        meta.flags,
        tuple(ADVISORIES[f] for f in meta.flags if f in ADVISORIES),
    )


def export_material(material, path, *, fmt: str | None = None, wavelength_m=None, overwrite: bool = False) -> Path:
    """Write a material as ``csv`` (the layout of the built-in tables), ``npz`` (with its metadata) or ``yml`` (refractiveindex.info page).

    A model needs ``wavelength_m``. Numbers are written with all their digits.
    """
    path = Path(path)
    fmt = fmt or path.suffix.lstrip(".")
    if fmt not in ("csv", "npz", "yml"):
        raise ValueError(f"fmt must be 'csv', 'npz' or 'yml', got {fmt!r}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    material = load_material(material) if isinstance(material, str) else material
    if wavelength_m is None:
        if not isinstance(material, Tabulated):
            raise ValueError(f"{type(material).__name__} is a model; pass the wavelengths as wavelength_m=")
        wl, n, k = (np.asarray(x) for x in (material.wavelength_m, material.n, material.k))
    else:
        wl = np.asarray(wavelength_m)
        z = np.asarray(nk(material, wl))
        n, k = z.real, z.imag
    meta = getattr(material, "meta", MaterialMeta())
    rows = [[repr(float(x)) for x in r] for r in zip(wl / units.um, n, k)]
    if fmt == "npz":
        data = io.BytesIO()
        np.savez(data, wavelength_m=wl, n=n, k=k, meta=json.dumps(meta._asdict()))
        _write_atomic(path, data.getvalue())
    elif fmt == "csv":
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(["wavelength_in_um", "n", "k"])
        writer.writerows(rows)
        _write_atomic(path, text.getvalue().encode())
    else:
        head = [f"REFERENCES: {json.dumps(meta.source)}", f"COMMENTS: {json.dumps(meta.method)}", "DATA:", "  - type: tabulated nk", "    data: |"]
        _write_atomic(path, "\n".join([*head, *("        " + " ".join(r) for r in rows), ""]).encode())
    return path
