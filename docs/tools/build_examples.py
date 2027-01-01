"""Copy the example notebooks to ``examples/`` and write the list in ``examples/README.md``: ``python docs/tools/build_examples.py``.

``docs/source/examples`` holds the originals: they are built and run. ``examples/`` is for people who look at the repository or download it. The copies differ only in
the path of their Colab badge and in the paths of pictures. ``tests/test_notebooks_lint.py`` fails when they are out of date.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE, COPY = ROOT / "docs" / "source" / "examples", ROOT / "examples"
PAGE = "https://tmmax.readthedocs.io/en/latest/examples"
HEAD = f"""# Examples

{{count}} notebooks, each about one question. Most end with a check against a formula or an independent calculation. Open them in Jupyter, or click the
Colab badge at the top of a notebook. They hold no stored pictures; the [gallery]({PAGE}/index.html) shows them with all results.

These files are copies of `docs/source/examples`. Change them there and run `python docs/tools/build_examples.py`.
"""
SECTION = re.compile(r"^(?P<title>[^\n]+)\n-{3,}\n(?P<body>.*?)(?=^[^\n]+\n-{3,}\n|\Z)", re.M | re.S)
ROW = re.compile(r"\* - :doc:`(\w+)`\n +- (.+)")


def copy_of(path: pathlib.Path) -> str:
    text = path.read_text(encoding="utf-8")
    return text.replace(f"docs/source/examples/{path.name}", f"examples/{path.name}").replace("](../_static/", "](../docs/source/_static/")


def readme() -> str:
    parts, count = [], 0
    for m in SECTION.finditer((SOURCE / "index.rst").read_text(encoding="utf-8")):
        rows = ROW.findall(m["body"])
        if rows:
            count += len(rows)
            parts += [f"\n## {m['title']}\n\n| notebook | what it shows |\n|---|---|\n", *(f"| [{n}]({n}.ipynb) | {about} |\n" for n, about in rows)]
    return HEAD.format(count=count) + "".join(parts)


if __name__ == "__main__":
    for old in COPY.glob("*.ipynb"):
        old.unlink()
    for path in sorted(SOURCE.glob("*.ipynb")):
        (COPY / path.name).write_text(copy_of(path), encoding="utf-8", newline="\n")
    (COPY / "README.md").write_text(readme(), encoding="utf-8", newline="\n")
    print(f"wrote {len(list(COPY.glob('*.ipynb')))} notebooks and the list to examples/")
