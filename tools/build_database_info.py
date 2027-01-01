"""Write the sources of the newer data sets into ``database_info/README.md``: ``python tools/build_database_info.py``.

The text between the two markers comes from ``tmmax/materials/data/provenance.json``. The entries of the materials of version 1.0 are written by hand.
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = ROOT / "database_info" / "README.md"
DATA = ROOT / "tmmax" / "materials" / "data" / "provenance.json"
BEGIN, END = "<!-- begin: written by tools/build_database_info.py -->\n", "<!-- end -->\n"


def entry(name: str, record: dict) -> str:
    low, high = record["table_range_um"]
    doi = f" [doi]({record['doi']})" if record["doi"] else ""
    facts = [f"{low:g} to {high:g} µm", f"[data file]({record['url']})", record["licence"]]
    lines = [f"- **{name}**", f"{record['source']}{doi}", ", ".join(facts)]
    if record["method"]:
        lines.append(f'**COMMENTS: "{record["method"]}"**')
    return "\n\n    ".join(" ".join(line.split()) for line in lines)


def section() -> str:
    records = json.loads(DATA.read_text(encoding="utf-8"))
    return "\n\n".join(entry(name, records[name]) for name in sorted(records, key=str.lower)) + "\n"


def updated(text: str) -> str:
    head, rest = text.split(BEGIN)
    return head + BEGIN + "\n" + section() + "\n" + END + rest.split(END)[1]


if __name__ == "__main__":
    README.write_text(updated(README.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    print(f"wrote {README.relative_to(ROOT)}")
