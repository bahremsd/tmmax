"""The map of the 1.x names is complete (CORE-10)."""

import csv
import importlib
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "source" / "dev" / "legacy_map.csv"
if not MAP.exists():
    pytest.skip("needs a checkout", allow_module_level=True)
ROWS = list(csv.DictReader(open(MAP, newline="", encoding="utf-8")))
SNAPSHOT = json.loads((pathlib.Path(__file__).parent / "api" / "public_api_v1.json").read_text(encoding="utf-8"))
KERNELS = ("angle", "wavevector", "fresnel", "reflect_transmit", "cascaded_matmul")


def test_one_row_per_name():
    names = [(r["module"], r["name"]) for r in ROWS]
    frozen = {(m, n) for kind in ("modules", "attributes") for m, entries in SNAPSHOT[kind].items() for n in entries}
    assert len(names) == len(set(names)) and set(names) == frozen


@pytest.mark.parametrize("row", ROWS, ids=lambda r: f"{r['module']}.{r['name']}")
def test_row(row):
    assert hasattr(importlib.import_module(row["module"]), row["name"])
    assert row["strategy"] in ("F", "A", "W")
    if row["module"].split(".")[-1] in KERNELS:
        assert row["strategy"] != "W"
