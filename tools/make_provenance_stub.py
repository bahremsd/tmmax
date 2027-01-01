"""Write the measured fields of ``tmmax/nk_data/provenance.json`` (MAT-01).

This is a one-off generator, not shipped in the wheel.  It fills only what can be
measured from the files: ``table_range_um`` (the exact Python float of the first
and last stored wavelength, no rounding), ``n_points``, ``dtype`` and
``sha256_npy`` (over the ``.npy`` bytes only).  Every hand-filled field is left
empty or ``"unknown"`` for a human to complete; a licence is never guessed.

The script refuses to overwrite an existing ``provenance.json``, so a second run
cannot silently discard the hand-filled sources.

Usage::

    python tools/make_provenance_stub.py
    python tools/make_provenance_stub.py --nk-data <folder> --output <file>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_NK_DATA = HERE.parent / "tmmax" / "nk_data"


def _record(npy_path: Path) -> dict:
    raw = npy_path.read_bytes()
    table = np.load(npy_path)
    return {
        "source": "",
        "doi": "",
        "url": "",
        "licence": "unknown",
        "method": "",
        "table_range_um": [float(table[0, 0]), float(table[0, -1])],
        "n_points": int(table.shape[1]),
        "dtype": table.dtype.name,
        "temperature_K": None,
        "sha256_npy": hashlib.sha256(raw).hexdigest(),
        "flags": [],
        "extended_from_um": None,
        "accepted_jumps": [],
        "notes": "",
    }


def build(nk_data: Path) -> dict[str, dict]:
    numpy_dir = nk_data / "numpy"
    names = sorted(path.stem for path in numpy_dir.glob("*.npy"))
    return {name: _record(numpy_dir / f"{name}.npy") for name in names}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk-data", type=Path, default=DEFAULT_NK_DATA)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or (args.nk_data / "provenance.json")

    if output.exists():
        print(f"refusing to overwrite {output}; edit it by hand", file=sys.stderr)
        return 1
    if not (args.nk_data / "numpy").is_dir():
        print(f"no numpy/ folder under {args.nk_data}", file=sys.stderr)
        return 1

    records = build(args.nk_data)
    output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} records to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
