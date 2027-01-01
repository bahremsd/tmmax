"""The Python blocks of the documentation run, page by page, in one namespace per page.

Write ``.. skip: why`` in front of a block that cannot run here (it needs a file, the network or a GPU).
"""

import pathlib
import re
import textwrap

import jax
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "source"

if not SOURCE.is_dir():
    pytest.skip("docs/ is not present (for example in a wheel-only job)", allow_module_level=True)

BLOCK = re.compile(
    r"(?P<skip>^ *\.\. skip:.*\n\n?)?^(?P<indent> *)\.\. code-block:: python\n(?: +:.*\n)*\n(?P<code>(?:(?:(?P=indent) {3}.*)?\n)+)", re.M
)


def blocks(path):
    text = path.read_text(encoding="utf-8") + "\n"
    return [(text[: m.start()].count("\n") + 1, textwrap.dedent(m["code"])) for m in BLOCK.finditer(text) if not m["skip"]]


PAGES = [
    p
    for p in sorted([*SOURCE.glob("*.rst"), *SOURCE.glob("user_guide/*.rst"), *SOURCE.glob("migration/*.rst"), *SOURCE.glob("dev/*.rst")])
    if blocks(p)
]


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_page(path, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMMAX_DATA_DIR", str(tmp_path))
    double = jax.config.jax_enable_x64
    names = {"__name__": "docs"}
    try:
        for line, code in blocks(path):
            try:
                exec(compile(code, f"{path.name}:{line}", "exec"), names)
            except Exception as error:
                raise AssertionError(f"{path.relative_to(ROOT)}, block at line {line}: {type(error).__name__}: {error}") from error
    finally:
        jax.config.update("jax_enable_x64", double)
