"""Host-side material tables for the legacy data path (PERF-01).

Private module (leading underscore): not part of the public API and never listed
in the API snapshot.

The legacy ``create_data`` used to build its ``(n, 3, max_n)`` table with about
forty small eager JAX calls per call.  Here the same table is built once with
NumPy and moved to the device once, and both the file read and the padded stack
are memoised.  A cached table is only reused while the file identity (path,
``st_mtime_ns``, ``st_size``) and the requested output dtype are unchanged, so a
rewritten ``.npy`` file (``add_material_to_nk_database``) can never be served
stale.  This is a memo of a deterministic read, not global configuration.

Only read-only NumPy arrays are cached; the device array is created by the caller
on every call, so a ``jax.default_device`` change takes effect at once.

No JAX import: this layer is pure NumPy plus ``os`` and ``functools``.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

__all__ = ["_file_key", "_load_table", "_padded_stack", "_clear_tables"]


def _table_path(name: str, root: str) -> str:
    """Return the ``.npy`` path for ``name`` below ``root`` (no existence check)."""
    return os.path.abspath(os.path.join(root, "numpy", f"{name}.npy"))


def _file_key(name: str, root: str) -> tuple[str, str, int, int]:
    """File identity of one material table: ``(name, abspath, st_mtime_ns, st_size)``.

    ``root`` is passed in (``tmmax.data.nk_data_dir`` in the library, a tmp copy in
    the tests) so the cache can never mix two databases.  A missing file raises the
    same ``FileNotFoundError`` as ``load_nk_data_numpy``; the raw text of ``os.stat``
    never escapes.  One ``stat`` per call: on a network disk every one costs.
    """
    path = _table_path(name, root)
    try:
        stat = os.stat(path)
    except (OSError, ValueError):
        raise FileNotFoundError(f"No data found for material '{name}' in 'nk_data/numpy/' folder (library database).") from None
    return (name, path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=256)
def _load_table(name: str, path: str, mtime_ns: int, size: int) -> np.ndarray:
    """Read one ``(3, N)`` table in its file dtype; read-only, memoised.

    ``mtime_ns`` and ``size`` are part of the key and deliberately unused in the
    body: they are the file identity that invalidates the memo.  Exceptions match
    ``load_nk_data_numpy`` (``IOError``/``OSError`` for a corrupt file,
    ``ValueError`` for an empty one).
    """
    del mtime_ns, size  # key only
    try:
        table = np.load(path)
    except Exception as error:
        raise IOError(f"An error occurred while loading data for '{name}': {error}") from error
    if table.size == 0:
        raise ValueError(f"The file for material '{name}' is empty or not in the expected format.")
    table.setflags(write=False)
    return table


@lru_cache(maxsize=64)
def _padded_stack(key: tuple, out_dtype: str) -> np.ndarray:
    """Build the ``(n, 3, max_n)`` table for ``key``; read-only, memoised.

    ``key`` is a tuple of ``_file_key`` results (names, paths and file identity),
    ``out_dtype`` the NumPy name of the dtype JAX uses at call time (so a dtype
    switch is a cache miss).  The wavelength row is scaled by ``1e-6`` in the FILE
    dtype and only then written into the output dtype: scaling after a cast to
    float64 changes the last bits under ``JAX_ENABLE_X64``.
    """
    dtype = np.dtype(out_dtype)
    tables = [_load_table(*entry) for entry in key]
    max_n = max((table.shape[1] for table in tables), default=0)
    out = np.empty((len(tables), 3, max_n), dtype=dtype)
    for index, table in enumerate(tables):
        if table.dtype.itemsize > dtype.itemsize:
            # JAX canonicalises a float64 .npy file to float32 when x64 is off;
            # only that widening/narrowing may happen before the scaling.
            table = table.astype(dtype)
        table = np.pad(table, ((0, 0), (0, max_n - table.shape[1])), mode="edge")
        out[index, 0] = table[0] * table.dtype.type(1e-6)
        out[index, 1:] = table[1:]
    out.setflags(write=False)
    return out


def _clear_tables() -> None:
    """Empty both caches (used by ``tmmax.data.clear_table_cache``)."""
    _load_table.cache_clear()
    _padded_stack.cache_clear()
