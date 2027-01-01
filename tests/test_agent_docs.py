"""The guide for coding agents: its code runs, its lists are up to date, its links lead somewhere."""

import pathlib
import re

import jax
import pytest

import tmmax
from tmmax.cli.main import main

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUIDE = pathlib.Path(tmmax.__file__).parent / ".agents" / "skills" / "tmmax"
PAGES = [GUIDE / "SKILL.md", *sorted((GUIDE / "references").glob("*.md"))]
LINK = re.compile(r"\]\(([^)\s]+)\)")
BLOCK = re.compile(r"^```python\n(.*?)^```", re.M | re.S)


def anchors(text):
    """Names that GitHub gives to the headings."""
    plain = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.*)$", plain, re.M)}


def broken_links(path):
    bad = []
    for link in LINK.findall(path.read_text(encoding="utf-8")):
        name, _, anchor = link.partition("#")
        if "://" in link:
            continue
        target = (path.parent / name).resolve() if name else path
        if not target.exists() or (anchor and anchor not in anchors(target.read_text(encoding="utf-8"))):
            bad.append(link)
    return bad


CODE = [GUIDE / "SKILL.md", GUIDE / "references" / "materials.md", pytest.param(GUIDE / "references" / "recipes.md", marks=pytest.mark.slow)]


@pytest.mark.parametrize("path", CODE, ids=lambda p: p.stem)
def test_code_runs(path, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib").use("Agg")
    pytest.importorskip("scipy")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMMAX_DATA_DIR", str(tmp_path))
    text, double, names = path.read_text(encoding="utf-8"), jax.config.jax_enable_x64, {"__name__": "guide"}
    try:
        for m in BLOCK.finditer(text):
            line = text[: m.start()].count("\n") + 1
            try:
                exec(compile(m[1], f"{path.name}:{line}", "exec"), names)
            except Exception as error:
                raise AssertionError(f"{path.name}, block at line {line}: {type(error).__name__}: {error}") from error
    finally:
        jax.config.update("jax_enable_x64", double)


def test_format_of_the_skill():
    """https://agentskills.io/specification"""
    text = PAGES[0].read_text(encoding="utf-8")
    head = dict(line.split(": ", 1) for line in text.split("---\n")[1].splitlines())
    assert head["name"] == GUIDE.name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", head["name"])
    assert len(head["description"]) <= 1024 and len(head["compatibility"]) <= 500
    assert not any(": " in value for value in head.values())  # would need quotes in YAML
    assert len(text.splitlines()) < 500


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_links(path):
    assert broken_links(path) == []


def test_names_of_materials_exist():
    known = set(tmmax.io.builtin_names())
    for path in PAGES[:1] + [p for p in PAGES if p.stem in ("recipes", "materials")]:
        for code in BLOCK.findall(path.read_text(encoding="utf-8")):
            named = set(re.findall(r'"([A-Z][\w]*_[A-Z]\w+\d{4}\w*)"', code))
            assert named <= known, path.name


def test_command(capsys):
    assert main(["guide"]) == 0
    assert "make_stack" in capsys.readouterr().out
    assert main(["guide", "api", "--find", "cone_quadrature"]) == 0
    assert capsys.readouterr().out.startswith("tmmax.measurement: - `cone_quadrature(")
    assert main(["guide", "nothing"]) == 1 and main(["guide", "api", "--find", "no such function"]) == 1


needs_repository = pytest.mark.skipif(not (ROOT / "docs" / "source").is_dir() or not (ROOT / "AGENTS.md").exists(), reason="needs the repository")


@needs_repository
def test_lists_are_up_to_date():
    """Run ``python tools/build_agent_docs.py`` after a change of a public name."""
    import build_agent_docs

    for name, text in (("api", build_agent_docs.build()), ("material_table", build_agent_docs.material_table())):
        assert (GUIDE / "references" / f"{name}.md").read_text(encoding="utf-8") == text, f"{name}.md is old: python tools/build_agent_docs.py"


@needs_repository
def test_files_of_the_repository():
    assert broken_links(ROOT / "AGENTS.md") == []
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for name in re.findall(r"`((?:tests|tools|docs|tmmax)/[\w./-]*)`", text):
        assert (ROOT / name).exists(), name


@needs_repository
def test_llms_txt():
    """https://llmstxt.org: a title, a summary in a quote, then lists of links. The links lead to pages that exist."""
    text = (ROOT / "docs" / "source" / "_extra" / "llms.txt").read_text(encoding="utf-8")
    assert re.match(r"# tmmax\n\n> .+\n", text)
    for url in LINK.findall(text):
        page = url.removeprefix("https://tmmax.readthedocs.io/en/latest/")
        raw = url.removeprefix("https://raw.githubusercontent.com/bahremsd/tmmax/master/")
        if page != url:
            assert page == "llms-full.txt" or (ROOT / "docs" / "source" / page).with_suffix(".rst").exists(), url
        elif raw != url:
            assert (ROOT / raw).exists(), url
