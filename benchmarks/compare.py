"""Compare two results of ``suite.py``: ``python benchmarks/compare.py old.json new.json [--limit 1.2]``. Prints slower cases and never fails: timings are noisy."""

import argparse
import json
import pathlib


def key(row):
    return tuple(row.get(k) for k in ("group", "engine", "layers", "angles", "wavelengths"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--limit", type=float, default=1.2)
    args = parser.parse_args()
    old, new = (json.loads(pathlib.Path(p).read_text()) for p in (args.old, args.new))
    if old["environment"]["cpu"] != new["environment"]["cpu"] or old["environment"]["devices"] != new["environment"]["devices"]:
        print("WARNING: different hardware")
    before = {key(r): r for r in old["rows"]}
    slower = 0
    for row in new["rows"]:
        ref = before.get(key(row))
        ratio = row["min_s"] / ref["min_s"] if ref else None
        if ratio and ratio > args.limit:
            slower += 1
            print(f"{ratio:5.2f}x slower  {key(row)}  {1e3 * ref['min_s']:.3f} -> {1e3 * row['min_s']:.3f} ms")
    print(f"{slower} of {len(new['rows'])} cases are more than {args.limit} times slower")


if __name__ == "__main__":
    main()
