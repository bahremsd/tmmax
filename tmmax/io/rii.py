"""refractiveindex.info: pages of one pinned database release, read from a local copy, the cache or the network.

M. N. Polyanskiy, "Refractiveindex.info database of optical constants", Sci. Data 11, 94 (2024). The database is in the public domain (CC0 1.0).
Nothing here runs at import or inside a traced function. ``pip install tmmax[rii]`` adds the YAML reader.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import units
from ..materials.models import Cauchy, Sellmeier
from ..materials.rii_formulas import rii_formula_n
from ..materials.types import MaterialMeta, Tabulated
from .paths import RII_PREFIX, user_cache_dir

__all__ = [
    "DEFAULT_RII_TAG",
    "RIIEntry",
    "RIIKey",
    "RIIOfflineError",
    "cached_table",
    "legacy_table",
    "load_rii",
    "parse_rii_name",
    "parse_rii_yaml",
    "rii_catalog",
]

DEFAULT_RII_TAG = "v2026-05-24"
_URL = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/{tag}/database/{path}"
_CATALOG = "catalog-nk.yml"
_SAMPLES = 2001


class RIIKey(NamedTuple):
    """One dataset: shelf, book (material) and page (dataset) of a database release."""

    shelf: str
    book: str
    page: str
    tag: str = DEFAULT_RII_TAG


class RIIEntry(NamedTuple):
    """One page of the catalogue."""

    shelf: str
    book: str
    page: str
    name: str
    data_path: str


class RIIOfflineError(FileNotFoundError):
    """The page is not in the cache and the network must not be used or cannot be reached."""


def parse_rii_name(name: str, *, tag: str = DEFAULT_RII_TAG) -> RIIKey | None:
    """``"ref.info-[main, SiO2, Malitson]"`` -> ``RIIKey``; ``None`` for a name that is not of this kind."""
    if not isinstance(name, str) or not name.startswith(RII_PREFIX):
        return None
    body = name[len(RII_PREFIX) :].strip()
    parts = [p.strip().strip("'\"") for p in body[1:-1].split(",", 2)] if body[:1] == "[" and body[-1:] == "]" else []
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"malformed name {name!r}; write 'ref.info-[shelf, book, page]', for example 'ref.info-[main, SiO2, Malitson]'")
    return RIIKey(*(unicodedata.normalize("NFC", p) for p in parts), tag)  # type: ignore[call-arg]


def _yaml():
    try:
        import yaml
    except ImportError as error:
        raise ImportError("refractiveindex.info pages need PyYAML: pip install tmmax[rii]") from error
    return yaml


# ---- one page --------------------------------------------------------------------------------------------------------


def _table(block, columns):
    rows = np.array([[float(x) for x in line.split()] for line in block["data"].splitlines() if line.strip()])
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    keep = np.concatenate([[True], np.diff(rows[:, 0]) > 0])
    return rows[keep, 0], *(rows[keep, i + 1] for i in range(columns))


def parse_rii_yaml(text: str, *, key: RIIKey, data_path: str = "", sha256: str = "", log_grid: int = _SAMPLES):
    """Turn the text of one page into a material. No files, no network.

    Formula 1 and 2 pages without absorption become ``Sellmeier`` and simple formula 5 pages ``Cauchy``. Every other formula is sampled on a dense
    grid (flag ``sampled_from_formula``). A page without ``k`` has ``k = 0`` and the flag ``k_missing``.
    """
    page = _yaml().safe_load(text)
    if "DATA" not in page:
        raise ValueError(f"{key}: this is not a page of a 2025 or newer database release")
    n_parts, k_parts = [], []
    for block in page["DATA"]:
        kind = str(block["type"])
        if kind == "tabulated nk":
            wl, n, k = _table(block, 2)
            n_parts.append((wl, n))
            k_parts.append((wl, k))
        elif kind == "tabulated n":
            n_parts.append(_table(block, 1))
        elif kind == "tabulated k":
            k_parts.append(_table(block, 1))
        elif kind.startswith("formula"):
            low, high = (float(x) for x in str(block["wavelength_range"]).split())
            coefficients = np.array([float(x) for x in str(block["coefficients"]).split()])
            n_parts.append((low, high, int(kind.split()[1]), coefficients))  # type: ignore[arg-type]
        else:
            raise ValueError(f"{key}: unknown data block {kind!r}")
    if len(n_parts) != 1 or len(k_parts) > 1:
        raise ValueError(f"{key}: ambiguous page, {len(n_parts)} blocks for n and {len(k_parts)} for k")
    is_formula = len(n_parts[0]) == 4
    low, high = n_parts[0][:2] if is_formula else (n_parts[0][0][0], n_parts[0][0][-1])
    if k_parts:
        low, high = max(low, k_parts[0][0][0]), min(high, k_parts[0][0][-1])
        if not low < high:
            raise ValueError(f"{key}: the ranges of n and k do not overlap")
    flags = [] if k_parts else ["k_missing"]
    conditions = page.get("CONDITIONS") or {}
    if conditions.get("direction"):
        flags.append("uniaxial_half")
    if is_formula and (k_parts or n_parts[0][2] not in (1, 2) and not _is_cauchy(*n_parts[0][2:])):  # type: ignore[call-arg, misc]
        flags.append("sampled_from_formula")
    try:
        temperature = float(conditions.get("temperature"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        temperature = None
    meta = MaterialMeta(
        name=f"{key.book} {key.page}",
        source=_plain(page.get("REFERENCES", "")),
        doi=_doi(page.get("REFERENCES", "")),
        method=_plain(page.get("COMMENTS", "")),
        wl_min_m=low * units.um,
        wl_max_m=high * units.um,
        temperature_K=temperature,
        flags=tuple(flags),
        provenance=("refractiveindex.info", key.tag, key.shelf, key.book, key.page, data_path, sha256, "CC0-1.0"),
    )
    if is_formula and "sampled_from_formula" not in flags:
        _, _, formula, c = n_parts[0]  # type: ignore[misc]
        if formula == 5:
            power = dict(zip(c[2::2], c[1::2]))
            return Cauchy(
                a=jnp.asarray(c[0] + power.get(0.0, 0.0)), b_um2=jnp.asarray(power.get(-2.0, 0.0)), c_um4=jnp.asarray(power.get(-4.0, 0.0)), meta=meta
            )
        pole = c[2::2] ** 2 if formula == 1 else c[2::2]
        return Sellmeier(b=jnp.asarray(c[1::2]), c_um2=jnp.asarray(pole), offset=jnp.asarray(c[0]), meta=meta)
    if is_formula:
        grid = np.geomspace(low, high, log_grid)
        if k_parts:
            inside = k_parts[0][0]
            grid = np.unique(np.concatenate([grid, inside[(inside >= low) & (inside <= high)]]))
        grid[0], grid[-1] = low, high
        n = _formula_float64(n_parts[0][2], n_parts[0][3], grid)  # type: ignore[misc]
    else:
        grid = n_parts[0][0]
        if k_parts and k_parts[0][0] is not grid and not np.array_equal(k_parts[0][0], grid):
            grid = np.union1d(grid, k_parts[0][0])
        grid = grid[(grid >= low) & (grid <= high)]
        n = np.interp(grid, *n_parts[0])
    k = np.interp(grid, *k_parts[0]) if k_parts else np.zeros_like(grid)
    return Tabulated(jnp.asarray(grid * units.um), jnp.asarray(n), jnp.asarray(k), meta=meta)


def _formula_float64(formula, c, grid):
    """Formula in double precision whatever the session's default dtype is."""
    import jax

    with jax.enable_x64(True) if hasattr(jax, "enable_x64") else jax.experimental.enable_x64():
        return np.asarray(rii_formula_n(formula, np.asarray(c, float), np.asarray(grid, float)))


def _is_cauchy(formula, c):
    return formula == 5 and set(c[2::2]) <= {0.0, -2.0, -4.0}


def _plain(text):
    """One line without HTML tags."""
    import html
    import re

    return " ".join(html.unescape(re.sub(r"<[^>]*>", "", str(text or ""))).split())[:400]


def _doi(text):
    import re

    found = re.search(r"https?://(?:dx\.)?doi\.org/[^\s\"'<>]+", str(text or ""))
    return found[0] if found else ""


# ---- cache and network -----------------------------------------------------------------------------------------------


def _offline(allow_network):
    return os.environ.get("TMMAX_OFFLINE", "") not in ("", "0") if allow_network is None else not allow_network


def _read(tag: str, path: str, local, allow_network) -> bytes:
    """Bytes of ``database/<path>``: from a local copy, from the cache (checked), or from the network (then cached)."""
    local = local or os.environ.get("TMMAX_RII_PATH")
    if ".." in Path(path).parts:
        raise ValueError(f"unsafe path {path!r}")
    if local:
        root = Path(local).expanduser()
        root = root / "database" if (root / "database").is_dir() else root
        return (root / path).read_bytes()
    parts = [urllib.parse.quote(p, safe="") for p in Path(path).parts]
    target = user_cache_dir() / "rii" / tag / Path(*parts)
    side = target.with_name(target.name + ".sha256")
    if target.exists() and side.exists():
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() != side.read_text().strip():
            raise ValueError(f"{target} is damaged; delete it and load the page again")
        return data
    hint = f"run once with a network connection: python -m tmmax.io.rii fetch {path!r}"
    if _offline(allow_network):
        raise RIIOfflineError(f"{path} of refractiveindex.info {tag} is not in the cache and the network is switched off; {hint}")
    request = urllib.request.Request(_URL.format(tag=tag, path="/".join(parts)), headers={"User-Agent": "tmmax"})
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            data = answer.read()
    except urllib.error.HTTPError:
        raise
    except OSError as error:
        raise RIIOfflineError(f"cannot download {path} of refractiveindex.info {tag}: {error}; {hint}") from error
    from .database import _write_atomic

    _write_atomic(target, data)
    _write_atomic(side, hashlib.sha256(data).hexdigest().encode())
    return data


def _walk_catalog(tree):
    for shelf in tree:
        for book in shelf.get("content", ()):
            for page in book.get("content", ()):
                if "PAGE" in page:
                    yield [str(shelf["SHELF"]), str(book["BOOK"]), str(page["PAGE"]), _plain(page.get("name")), str(page["data"])]


@lru_cache(maxsize=4)
def _catalog(tag, local, allow_network) -> tuple[RIIEntry, ...]:
    raw = _read(tag, _CATALOG, local, allow_network)
    digest = hashlib.sha256(raw).hexdigest()
    compact = user_cache_dir() / "rii" / tag / f"catalog-{digest[:16]}.json"
    if compact.exists():
        rows = json.loads(compact.read_text(encoding="utf-8"))
    else:
        yaml = _yaml()
        rows = list(_walk_catalog(yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))))
        if not local:
            from .database import _write_atomic

            _write_atomic(compact, json.dumps(rows, ensure_ascii=False).encode())
    return tuple(RIIEntry(*row) for row in rows)


def rii_catalog(*, tag: str = DEFAULT_RII_TAG, path=None, allow_network: bool | None = None) -> tuple[RIIEntry, ...]:
    """All pages of a release. ``path`` is a local copy of the database; ``allow_network=False`` never downloads."""
    local = path or os.environ.get("TMMAX_RII_PATH")
    return _catalog(tag, str(local) if local else None, allow_network)


def load_rii(shelf, book: str | None = None, page: str | None = None, *, tag=None, path=None, allow_network: bool | None = None):
    """Load a page as a material: ``load_rii("main", "SiO2", "Malitson")``, a ``RIIKey`` or a ``"ref.info-[...]"`` string.

    A page is downloaded once and then read from the cache. The material carries the release tag and the checksum in ``meta.provenance``.
    """
    if isinstance(shelf, RIIKey):
        key = shelf if tag is None else shelf._replace(tag=tag)
    elif book is None:
        key = parse_rii_name(shelf, tag=tag or DEFAULT_RII_TAG)  # type: ignore[assignment]
        if key is None:
            raise ValueError(f"{shelf!r} is not a refractiveindex.info name")
    else:
        key = RIIKey(shelf, book, page or "", tag or DEFAULT_RII_TAG)
    entries = rii_catalog(tag=key.tag, path=path, allow_network=allow_network)
    same = {unicodedata.normalize("NFC", e.data_path): e for e in entries if tuple(unicodedata.normalize("NFC", x) for x in e[:3]) == key[:3]}
    if not same:
        raise LookupError(_not_found(key, entries))
    if len(same) > 1:
        raise LookupError(f"{key[:3]} names several pages: {sorted(same)}")
    entry = next(iter(same.values()))
    data = _read(key.tag, f"data/{entry.data_path}", path, allow_network)
    return parse_rii_yaml(data.decode("utf-8"), key=key, data_path=entry.data_path, sha256=hashlib.sha256(data).hexdigest())


def _not_found(key, entries):
    for level, what in enumerate(("shelf", "book", "page")):
        names = {e[level] for e in entries if e[:level] == key[:level]}
        if key[level] not in names:
            near = difflib.get_close_matches(key[level], names, 4, 0.4) or sorted(names)[:8]
            return (
                f"refractiveindex.info {key.tag} has no {what} {key[level]!r}" + (f" in {', '.join(key[:level])}" if level else "") + f"; try {near}"
            )
    return f"refractiveindex.info {key.tag} has no page {key[:3]}"


def legacy_table(name: str) -> np.ndarray:
    """``(3, M)`` float64 table ``[wavelength in um, n, k]`` of a ``"ref.info-[...]"`` name for the 1.x functions."""
    from ..materials.evaluate import nk

    material = load_rii(name)
    if isinstance(material, Tabulated):
        wl, n, k = (np.asarray(x, float) for x in (material.wavelength_m, material.n, material.k))
        return np.stack([wl / units.um, n, k])
    grid = np.geomspace(material.meta.wl_min_m, material.meta.wl_max_m, _SAMPLES)
    z = np.asarray(nk(material, jnp.asarray(grid)))
    return np.stack([grid / units.um, z.real, z.imag]).astype(float)


def cached_table(name: str) -> tuple[str, str]:
    """Write :func:`legacy_table` once into the cache; return the file stem and the folder that ``create_data`` reads."""
    from .database import _write_atomic

    stem = hashlib.sha256(f"{DEFAULT_RII_TAG} {parse_rii_name(name)[:3]}".encode()).hexdigest()[:24]  # type: ignore[index]
    root = user_cache_dir() / "rii" / DEFAULT_RII_TAG / "tables"
    target = root / "numpy" / f"{stem}.npy"
    if not target.exists():
        data = io.BytesIO()
        np.save(data, legacy_table(name))
        _write_atomic(target, data.getvalue())
    return stem, str(root)


def _main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m tmmax.io.rii", description="Download pages of refractiveindex.info into the cache.")
    parser.add_argument("command", choices=["fetch", "search"])
    parser.add_argument("names", nargs="+", help="ref.info-[shelf, book, page] names, or words to search for")
    args = parser.parse_args(argv)
    if args.command == "search":
        words = [w.casefold() for w in args.names]
        for e in rii_catalog():
            if all(w in " ".join(e).casefold() for w in words):
                print(f"{RII_PREFIX}[{e.shelf}, {e.book}, {e.page}]  {e.name}")
        return 0
    for name in args.names:
        print(name, "->", load_rii(name).meta.name)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
