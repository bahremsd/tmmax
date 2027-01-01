"""Material-table data validator (MAT-01).

Pure NumPy and the standard library: this module never imports JAX, pandas,
matplotlib, ``os`` or network code, so a contributor can run it without JAX
installed.  ``validate_table`` is a pure function of arrays; ``check_library_dir``
is the only I/O and reads the raw ``.npy``/``.csv`` files, never the PERF-01
table cache (that cache may pad or reorder a table, so its ranges and bytes are
not the file's).

Run it on a folder with::

    python -m tmmax.materials.validate tmmax/nk_data

Exit code 0 means no issue of severity ``"error"``; 1 means at least one.  The
command prints and never writes a file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from importlib import resources
from pathlib import Path
from typing import Mapping, NamedTuple

import numpy as np

__all__ = ["DataIssue", "check_library_dir", "load_provenance", "main", "validate_table"]

__all__ = ["DataIssue", "validate_table", "check_library_dir", "load_provenance", "main"]

#: Absolute extinction coefficient below which a value is numerical noise.
#: It is the ``k_negative`` info/error boundary and the floor of the dlog rule.
K_NOISE_FLOOR = 1e-12

#: ``|dn|/n`` above this between neighbours is a jump.
JUMP_DN_LIMIT = 0.1

#: ``|dlog10 k|`` above this between neighbours is a jump.
JUMP_DLOG_LIMIT = 1.0

#: A wavelength outside this interval is probably metres or nanometres.  A table
#: in nanometres below 10000 nm is *not* detected by this check.
WL_MIN_UM = 1e-3
WL_MAX_UM = 1e4

_CSV_HEADER = ["wavelength_in_um", "n", "k"]


class DataIssue(NamedTuple):
    """One finding of the validator.

    ``severity`` is ``"error"`` (a table the solver cannot trust), ``"warning"``
    (a possible splice or a narrow range) or ``"info"`` (a known, accepted
    deviation such as CdS's negative-k noise).
    """

    material: str
    check: str
    severity: str
    detail: str


def _issue(name: str, check: str, severity: str, detail: str) -> DataIssue:
    return DataIssue(material=name, check=check, severity=severity, detail=detail)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` index runs of ``True`` in ``mask``."""
    runs: list[tuple[int, int]] = []
    start = None
    for index, flag in enumerate(mask):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _jump_issues(
    name: str,
    wavelength: np.ndarray,
    n: np.ndarray,
    k: np.ndarray,
    accepted: list[Mapping],
) -> list[DataIssue]:
    """One ``jump`` issue per contiguous run, separately for the two rules."""
    issues: list[DataIssue] = []
    if wavelength.size < 2:
        return issues

    safe_n = np.where(n[:-1] > 0, n[:-1], np.nan)
    dn = np.abs(n[1:] - n[:-1]) / safe_n
    dn_mask = np.nan_to_num(dn, nan=0.0) > JUMP_DN_LIMIT

    both = (k[:-1] >= K_NOISE_FLOOR) & (k[1:] >= K_NOISE_FLOOR)
    dlog = np.zeros(wavelength.size - 1, dtype=float)
    if np.any(both):
        dlog[both] = np.abs(np.log10(k[1:][both]) - np.log10(k[:-1][both]))
    dlog_mask = dlog > JUMP_DLOG_LIMIT

    for rule, mask, values in (
        ("dn/n", dn_mask, np.nan_to_num(dn, nan=0.0)),
        ("dlog10k", dlog_mask, dlog),
    ):
        for start, stop in _runs(mask):
            lo = float(wavelength[start])
            hi = float(wavelength[stop + 1])
            peak = float(np.max(values[start : stop + 1]))
            text = f"jump in {'n' if rule == 'dn/n' else 'k'}: {lo:.6g} -> {hi:.6g} um (rule {rule}, peak {peak:.4g})"
            severity = "warning"
            for entry in accepted:
                if lo >= float(entry["from_um"]) and hi <= float(entry["to_um"]):
                    severity = "info"
                    text = f"{text}; accepted: {entry['reason']}"
                    break
            issues.append(_issue(name, "jump", severity, text))
    return issues


def validate_table(
    wavelength_um,
    n,
    k,
    *,
    name: str = "",
    allow_gain: bool = False,
    meta: Mapping | None = None,
) -> tuple[DataIssue, ...]:
    """Check one ``[wavelength, n, k]`` table and return its issues.

    Parameters
    ----------
    wavelength_um, n, k:
        One-dimensional arrays, wavelengths in micrometres, ``N = n + ik`` with
        ``k > 0`` meaning loss.  They are not modified.
    name:
        Material name used in every issue (the folder passes the file stem).
    allow_gain:
        When true, a ``k < -K_NOISE_FLOOR`` is not an error (a table that says so).
    meta:
        The provenance record.  Only ``table_range_um`` and ``accepted_jumps``
        are read, so a missing/extra key never changes the array checks.

    The ``wl_range_suspicious`` check flags wavelengths outside
    ``1e-3 .. 1e4`` micrometres (metres or nanometres are likely).  A table in
    nanometres below 10000 nm is *not* detected.  The ``range_mismatch`` check
    compares the first and last stored wavelength with ``meta["table_range_um"]``
    by exact equality.
    """
    wavelength = np.asarray(wavelength_um, dtype=float).reshape(-1)
    n_arr = np.asarray(n, dtype=float).reshape(-1)
    k_arr = np.asarray(k, dtype=float).reshape(-1)
    issues: list[DataIssue] = []

    if wavelength.size != n_arr.size or wavelength.size != k_arr.size:
        return (_issue(name, "shape_mismatch", "error", f"wavelength, n and k have shapes {wavelength.shape}, {n_arr.shape} and {k_arr.shape}"),)

    if not np.all(np.isfinite(wavelength)):
        issues.append(_issue(name, "non_finite", "error", "wavelength contains NaN or infinity"))
    if not np.all(np.isfinite(n_arr)):
        issues.append(_issue(name, "non_finite", "error", "n contains NaN or infinity"))
    if not np.all(np.isfinite(k_arr)):
        issues.append(_issue(name, "non_finite", "error", "k contains NaN or infinity"))

    if wavelength.size > 1 and not np.all(np.diff(wavelength) > 0):
        issues.append(_issue(name, "wl_not_increasing", "error", "wavelength is not strictly increasing (unsorted or duplicate value)"))

    finite_n = n_arr[np.isfinite(n_arr)]
    if np.any(finite_n <= 0):
        issues.append(_issue(name, "n_not_positive", "error", f"n must be positive; found {float(np.min(finite_n)):.4g}"))

    finite_k = k_arr[np.isfinite(k_arr)]
    gain = finite_k < -K_NOISE_FLOOR
    noise = (finite_k >= -K_NOISE_FLOOR) & (finite_k < 0)
    if np.any(gain) and not allow_gain:
        issues.append(
            _issue(
                name,
                "k_negative",
                "error",
                f"k < -1e-12 is gain; found {float(np.min(finite_k)):.4g} (pass allow_gain=True only for a table that says so)",
            )
        )
    elif np.any(noise):
        issues.append(
            _issue(
                name, "k_negative", "info", f"k is slightly negative (numerical noise, min {float(np.min(finite_k)):.3g}); the table is not edited"
            )
        )

    finite_wl = wavelength[np.isfinite(wavelength)]
    if finite_wl.size and (np.any(finite_wl < WL_MIN_UM) or np.any(finite_wl > WL_MAX_UM)):
        issues.append(
            _issue(
                name,
                "wl_range_suspicious",
                "warning",
                f"wavelength outside {WL_MIN_UM:g}..{WL_MAX_UM:g} um "
                f"(min {float(np.min(finite_wl)):.4g}, "
                f"max {float(np.max(finite_wl)):.4g}): metres? nm?",
            )
        )

    accepted = list((meta or {}).get("accepted_jumps", []))
    issues.extend(_jump_issues(name, wavelength, n_arr, k_arr, accepted))

    if meta is not None and "table_range_um" in meta:
        expected = meta["table_range_um"]
        if wavelength.size:
            actual = (float(wavelength[0]), float(wavelength[-1]))
            if actual != (float(expected[0]), float(expected[1])):
                issues.append(
                    _issue(
                        name,
                        "range_mismatch",
                        "error",
                        f"table range {actual[0]:.6g}..{actual[1]:.6g} um "
                        f"differs from provenance {float(expected[0]):.6g}"
                        f"..{float(expected[1]):.6g} um",
                    )
                )
    return tuple(issues)


# ---------------------------------------------------------------------------
# The edge: reading the package's raw files
# ---------------------------------------------------------------------------


def _read_bytes(base, *parts: str) -> bytes:
    """Read a file below ``base`` (a Path or an importlib Traversable)."""
    node = base
    for part in parts:
        node = node.joinpath(part)
    return node.read_bytes()


def _read_text(base, *parts: str) -> str:
    return _read_bytes(base, *parts).decode("utf-8")


def _stems(base, folder: str, suffix: str) -> list[str]:
    directory = base.joinpath(folder)
    if not directory.is_dir():
        return []
    return sorted(entry.name[: -len(suffix)] for entry in directory.iterdir() if entry.name.endswith(suffix))


def load_provenance(path=None) -> dict[str, dict]:
    """Read ``provenance.json`` (package default) and return ``name -> record``.

    ``path`` follows one rule for a ``str`` and a :class:`Path` alike: if it is a
    directory, ``<path>/provenance.json`` is read; otherwise ``path`` itself is
    read as the file.  ``None`` reads the bundled record.
    """
    if path is None:
        node = resources.files("tmmax").joinpath("nk_data", "provenance.json")
    else:
        node = Path(path) if isinstance(path, str) else path
        if node.is_dir():
            node = node.joinpath("provenance.json")
    text = node.read_text(encoding="utf-8")
    return json.loads(text)


def _records_or_empty(path) -> dict[str, dict]:
    """``load_provenance`` on the edge: a missing record file means "no records"."""
    try:
        return load_provenance(path)
    except (FileNotFoundError, NotADirectoryError):
        return {}


def _parse_csv(text: str) -> tuple[list[str], np.ndarray]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return [], np.empty((0, 3))
    header = [cell.strip() for cell in rows[0]]
    body = [[float(cell) for cell in row] for row in rows[1:] if row]
    return header, np.asarray(body, dtype=float)


def check_library_dir(path) -> tuple[DataIssue, ...]:
    """Check every ``numpy/<Name>.npy`` and ``csv/<Name>.csv`` in a folder.

    The folder must contain ``numpy/`` and ``csv/`` sub-directories and a
    ``provenance.json``.  Only the raw files are read: the PERF-01 table cache in
    ``tmmax._tables`` is never used, so padding or reordering cannot change a
    range or a hash.  SHA-256 is taken over the ``.npy`` bytes only (a CSV hash
    would break under ``git autocrlf`` on Windows).

    Issue names on this edge: ``csv_missing``, ``csv_mismatch``, ``csv_header``,
    ``csv_unreadable``, ``dtype``, ``dtype_mismatch``, ``provenance_missing``,
    ``sha256_mismatch``, ``orphan_record``, ``csv_without_npy``, plus every issue
    of :func:`validate_table`.  The function only returns issues: a missing
    ``provenance.json`` gives ``provenance_missing`` for every material, and an
    unreadable CSV gives ``csv_unreadable`` for that material while the rest are
    still checked.
    """
    if isinstance(path, str):
        path = Path(path)
    names = _stems(path, "numpy", ".npy")
    records = _records_or_empty(path)
    issues: list[DataIssue] = []

    csv_stems = set(_stems(path, "csv", ".csv"))
    for stem in sorted(csv_stems - set(names)):
        issues.append(_issue(stem, "csv_without_npy", "error", "csv file has no matching numpy file"))

    for stem in names:
        raw = _read_bytes(path, "numpy", f"{stem}.npy")
        table = np.load(io.BytesIO(raw))
        table = np.asarray(table)
        issues_from_table = validate_table(table[0], table[1], table[2], name=stem, meta=records.get(stem))
        issues.extend(issues_from_table)

        record = records.get(stem)
        if record is None:
            issues.append(_issue(stem, "provenance_missing", "error", "no provenance record for this material"))
        else:
            digest = hashlib.sha256(raw).hexdigest()
            if digest != record.get("sha256_npy"):
                issues.append(_issue(stem, "sha256_mismatch", "error", f"npy sha256 {digest} differs from provenance {record.get('sha256_npy')}"))
            if table.dtype.name != "float32":
                issues.append(_issue(stem, "dtype", "info", f"numpy dtype is {table.dtype.name}, not float32"))
            if table.dtype.name != record.get("dtype"):
                issues.append(
                    _issue(stem, "dtype_mismatch", "error", f"numpy dtype {table.dtype.name} differs from provenance {record.get('dtype')}")
                )

        if stem not in csv_stems:
            issues.append(_issue(stem, "csv_missing", "error", "numpy file has no matching csv file"))
            continue
        try:
            header, csv_table = _parse_csv(_read_text(path, "csv", f"{stem}.csv"))
        except (ValueError, OSError) as error:
            issues.append(_issue(stem, "csv_unreadable", "error", f"csv cannot be parsed: {error}"))
            continue
        if header != _CSV_HEADER:
            issues.append(_issue(stem, "csv_header", "info", f"csv header is {header}, expected {_CSV_HEADER}"))
        if csv_table.shape != table.T.shape or not np.allclose(csv_table, table.T, rtol=1e-6, atol=0):
            issues.append(_issue(stem, "csv_mismatch", "error", "csv differs from numpy beyond rtol=1e-6, atol=0"))

    for stem in sorted(set(records) - set(names)):
        issues.append(_issue(stem, "orphan_record", "error", "provenance record has no numpy file"))

    return tuple(sorted(issues, key=lambda issue: (issue.material, issue.check, issue.severity, issue.detail)))


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m tmmax.materials.validate <folder>`` (prints, never writes)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m tmmax.materials.validate <folder>", file=sys.stderr)
        return 2
    issues = check_library_dir(argv[0])
    for issue in issues:
        print(f"{issue.severity}: {issue.material}: {issue.check}: {issue.detail}")
    errors = sum(1 for issue in issues if issue.severity == "error")
    print(f"{len(issues)} issue(s), {errors} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
