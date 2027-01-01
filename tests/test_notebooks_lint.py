"""Lint the example and workshop notebooks (DOC-03).

Pure JSON checks, no JAX, no ``nbformat`` import: the ``test`` extra does not ship
``nbformat``, so the structure is validated directly on the parsed JSON.

Every notebook in ``docs/source/examples`` and ``docs/source/tmmax_workshops`` must:
  * be nbformat 4.4 or 4.5, with unique cell ids in 4.5 and no ids in 4.4;
  * start with a badge cell whose Colab URL is this file's own repository path;
  * store no outputs and no execution counts;
  * have no unguarded ``%pip``/``!pip`` magic;
  * have no ``.savefig(`` call and no ``savefig=True``;
  * be reachable from a Sphinx toctree.
"""

import importlib.util
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

if not DOCS.is_dir():
    pytest.skip("docs/ is not present (for example in a wheel-only job)", allow_module_level=True)

NOTEBOOK_FOLDERS = ("docs/source/examples", "docs/source/tmmax_workshops", "docs/source/migration")
BADGE_PREFIX = "https://colab.research.google.com/github/bahremsd/tmmax/blob/master/"
BADGE_IMAGE = "https://colab.research.google.com/assets/colab-badge.svg"
COLAB_GUARD = 'if "google.colab" in sys.modules:'
EXPECTED_NOTEBOOKS = 50

NOTEBOOKS = sorted(path for folder in NOTEBOOK_FOLDERS for path in (ROOT / folder).glob("*.ipynb"))


def _repo_path(path):
    return pathlib.Path(path).resolve().relative_to(ROOT).as_posix()


def _source(cell):
    return "".join(cell["source"])


def ids(path):
    return "notebook-lint[%s]" % pathlib.Path(path).name


def test_every_notebook_found():
    assert len(NOTEBOOKS) == EXPECTED_NOTEBOOKS, "expected %d notebooks under %s, found %d: %s" % (
        EXPECTED_NOTEBOOKS,
        NOTEBOOK_FOLDERS,
        len(NOTEBOOKS),
        NOTEBOOKS,
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_notebook_structure(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    minor = notebook["nbformat_minor"]
    assert minor in (4, 5), "unexpected nbformat_minor %r" % (minor,)
    assert notebook["cells"]
    if minor == 5:
        cell_ids = [cell.get("id") for cell in notebook["cells"]]
        assert all(cell_ids), "nbformat 4.5 cells must all carry an id: %r" % (
            [cell.get("cell_type") for cell in notebook["cells"] if not cell.get("id")],
        )
        assert len(set(cell_ids)) == len(cell_ids), "duplicate cell ids: %r" % (cell_ids,)
    else:
        assert not any("id" in cell for cell in notebook["cells"]), "nbformat 4.4 notebooks must not carry cell ids"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_badge_points_at_this_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    first = notebook["cells"][0]
    assert first["cell_type"] == "markdown", "the badge must be the first cell"
    text = _source(first)
    expected = BADGE_PREFIX + _repo_path(path)
    assert expected in text, "badge URL %r not found in the first cell" % (expected,)
    assert BADGE_IMAGE in text


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_no_stored_outputs(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert not cell.get("outputs"), "cell %d stores outputs" % (index,)
        assert cell.get("execution_count") is None, "cell %d has an execution_count" % (index,)


def _pip_magic_lines(source):
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("%pip") or stripped.startswith("!pip"):
            yield line, len(line) - len(line.lstrip())


def _is_guarded(source, line):
    """True when ``line`` sits inside an ``if "google.colab" in sys.modules:`` block."""
    lines = source.splitlines()
    index = lines.index(line)
    indent = len(line) - len(line.lstrip())
    stack = []
    for candidate in lines[:index]:
        stripped = candidate.strip()
        if not stripped:
            continue
        candidate_indent = len(candidate) - len(candidate.lstrip())
        while stack and stack[-1][0] >= candidate_indent:
            stack.pop()
        stack.append((candidate_indent, stripped.startswith(COLAB_GUARD)))
    while stack and stack[-1][0] >= indent:
        stack.pop()
    return any(guarded for _, guarded in stack)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_pip_magic_is_colab_guarded(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        text = _source(cell)
        for line, _ in _pip_magic_lines(text):
            assert _is_guarded(text, line), "unguarded pip magic in cell %d of %s: %r" % (index, path.name, line.strip())


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_no_savefig(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        text = _source(cell)
        assert ".savefig(" not in text, "cell %d calls savefig()" % (index,)
        assert not re.search(r"savefig\s*=\s*True", text), "cell %d passes savefig=True" % (index,)


def _toctree_entries():
    """Every line inside a ``.. toctree::`` block in the Sphinx sources."""
    entries = []
    for path in sorted((DOCS / "source").glob("**/*.rst")):
        lines = path.read_text(encoding="utf-8").splitlines()
        in_block = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(".. toctree::"):
                in_block = True
                continue
            if in_block:
                if not stripped:
                    continue
                if line[:1].isspace():
                    entries.append((path, stripped))
                else:
                    in_block = False
    return entries


@pytest.mark.parametrize("path", NOTEBOOKS, ids=ids)
def test_notebook_is_in_a_toctree(path):
    entries = _toctree_entries()
    assert entries, "no toctree entries found in docs/source"
    expected = path.stem
    hits = [(rst, entry) for rst, entry in entries if entry.split("/")[-1].split(".ipynb")[0] == expected]
    assert hits, "%s is not referenced by any toctree (entries: %r)" % (
        path.name,
        [entry for _, entry in entries],
    )


def test_folder_examples_is_up_to_date():
    """``examples/`` holds a copy of every example. Run ``python docs/tools/build_examples.py`` after a change."""
    spec = importlib.util.spec_from_file_location("build_examples", DOCS / "tools" / "build_examples.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    originals = {p.name: p for p in build.SOURCE.glob("*.ipynb")}
    assert {p.relative_to(build.COPY).as_posix() for p in build.COPY.rglob("*.ipynb")} == set(originals)
    for name, path in originals.items():
        text = (build.COPY / name).read_text(encoding="utf-8")
        assert text == build.copy_of(path), f"examples/{name} is out of date"
        assert BADGE_PREFIX + "examples/" + name in text
        for picture in re.findall(r"\]\((\.\./[^)]+)\)", text):
            assert (build.COPY / picture).is_file(), f"examples/{name}: {picture}"
    listed = (build.COPY / "README.md").read_text(encoding="utf-8")
    assert listed == build.readme()
    assert set(re.findall(r"\]\((\w+\.ipynb)\)", listed)) == set(originals)
