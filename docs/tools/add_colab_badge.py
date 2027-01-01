"""Insert (or update) the "Open in Colab" badge as the first cell of a notebook.

One-off helper for DOC-03. Idempotent: running it twice leaves the file unchanged.

Usage:
    python docs/tools/add_colab_badge.py [NOTEBOOK ...]

With no arguments every notebook under ``docs/source/examples`` and
``docs/source/tmmax_workshops`` is processed.
"""

import json
import pathlib
import sys

BADGE_PREFIX = "https://colab.research.google.com/github/bahremsd/tmmax/blob/master/"
BADGE_IMAGE = "https://colab.research.google.com/assets/colab-badge.svg"
BADGE_ID = "colab-badge"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FOLDERS = ("docs/source/examples", "docs/source/tmmax_workshops")


def badge_url(notebook_path):
    """Colab URL of a notebook; the path is relative to the repository root."""
    return BADGE_PREFIX + pathlib.Path(notebook_path).resolve().relative_to(REPO_ROOT).as_posix()


def badge_source(url):
    return "[![Open In Colab](%s)](%s)" % (BADGE_IMAGE, url)


def _is_badge(cell):
    return cell.get("cell_type") == "markdown" and BADGE_IMAGE in "".join(cell["source"])


def add_badge(notebook, notebook_path):
    """Return the notebook dict with the badge as the first cell (same object)."""
    url = badge_url(notebook_path)
    cells = notebook["cells"]
    for index, cell in enumerate(cells):
        if _is_badge(cell):
            del cells[index]
            break
    cell = {"cell_type": "markdown", "metadata": {}, "source": [badge_source(url)]}
    if notebook.get("nbformat_minor", 0) >= 5:
        cell["id"] = BADGE_ID
    cells.insert(0, cell)
    return notebook


def main(argv):
    if argv:
        paths = [pathlib.Path(p) for p in argv]
    else:
        paths = []
        for folder in FOLDERS:
            paths.extend(sorted((REPO_ROOT / folder).glob("*.ipynb")))
    for path in paths:
        before = path.read_text(encoding="utf-8")
        notebook = json.loads(before)
        add_badge(notebook, path)
        text = json.dumps(notebook, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
        if text != before:
            path.write_text(text, encoding="utf-8", newline="")
        print("%s %s" % ("updated" if text != before else "unchanged", path.as_posix()))


if __name__ == "__main__":
    main(sys.argv[1:])
