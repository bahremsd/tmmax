"""Build ``tmmax/materials/data`` from a local copy of the pinned refractiveindex.info release (MAT-07). Not shipped.

git clone --depth 1 --branch v2026-05-24 https://github.com/polyanskiy/refractiveindex.info-database rii
python tools/build_materials.py --rii rii
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import jax
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
jax.config.update("jax_enable_x64", True)

from tmmax import units  # noqa: E402
from tmmax.io.rii import RIIKey, parse_rii_yaml  # noqa: E402
from tmmax.materials import Sellmeier, nk  # noqa: E402
from tmmax.materials.validate import validate_table  # noqa: E402

NAME = re.compile(r"[A-Z a-z0-9]+(_[A-Za-z0-9]+)+")


def build_entry(entry: dict, rii: Path, tag: str, license_id: str, out: Path) -> dict:
    raw = (rii / "database" / "data" / entry["page"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    parts = Path(entry["page"]).parts
    key = RIIKey(parts[0], parts[-3] if parts[-2] == "nk" else parts[-2], Path(entry["page"]).stem, tag)
    material = parse_rii_yaml(raw.decode("utf-8"), key=key, data_path=entry["page"], sha256=digest, log_grid=2001)
    meta, record = material.meta, {}
    if isinstance(material, Sellmeier):
        grid = np.geomspace(meta.wl_min_m, meta.wl_max_m, 2001)
        z = np.asarray(nk(material, grid))
        table = np.stack([grid / units.um, z.real, z.imag])
        record["sellmeier"] = {"b": np.asarray(material.b).tolist(), "c_um2": np.asarray(material.c_um2).tolist(), "offset": float(material.offset)}
    else:
        table = np.stack([np.asarray(material.wavelength_m) / units.um, material.n, material.k])
    table = np.array([[float(f"{x:.12g}") for x in row] for row in table])  # the decimals of the source, without unit round-off
    issues = [i for i in validate_table(*table, name=entry["name"]) if i.severity == "error"]
    if issues or not NAME.fullmatch(entry["name"]):
        raise SystemExit(f"{entry['name']}: {issues or 'bad name'}")
    npy = io.BytesIO()
    np.save(npy, table)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["wavelength_in_um", "n", "k"])
    writer.writerows([repr(float(x)) for x in row] for row in table.T)
    (out / "numpy" / f"{entry['name']}.npy").write_bytes(npy.getvalue())
    (out / "csv" / f"{entry['name']}.csv").write_text(text.getvalue(), encoding="utf-8", newline="\n")
    return {
        "source": meta.source,
        "doi": meta.doi,
        "url": f"https://github.com/polyanskiy/refractiveindex.info-database/blob/{tag}/database/data/{entry['page']}",
        "licence": license_id,
        "method": meta.method,
        "table_range_um": [table[0, 0], table[0, -1]],
        "n_points": table.shape[1],
        "dtype": "float64",
        "temperature_K": meta.temperature_K,
        "sha256_npy": hashlib.sha256(npy.getvalue()).hexdigest(),
        "flags": list(meta.flags),
        "provenance": list(meta.provenance[:-1]) + [license_id],
        "tags": entry["for"],
        **record,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rii", type=Path, required=True, help="clone of the database at the pinned tag")
    parser.add_argument("--pack", type=Path, default=ROOT / "tools" / "materials_pack.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "tmmax" / "materials" / "data")
    args = parser.parse_args(argv)
    pack = yaml.safe_load(args.pack.read_text(encoding="utf-8"))
    if "CC0 1.0" not in (args.rii / "LICENSE").read_text(encoding="utf-8")[:200]:
        raise SystemExit("the licence of the database has changed")
    for sub in ("numpy", "csv"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    index = {e["name"]: build_entry(e, args.rii, pack["rii_tag"], pack["license"], args.out) for e in pack["materials"]}
    (args.out / "provenance.json").write_text(
        json.dumps(dict(sorted(index.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(index)} materials")
    return 0


if __name__ == "__main__":
    sys.exit(main())
