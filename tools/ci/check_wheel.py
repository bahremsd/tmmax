"""Build-free wheel checker: validate one wheel and test it from outside the repo.

The wheel-content rules are the ones in ``tools/check_wheel_contents.py``; this
tool reuses them and adds only the steps the guide (TEST-08 step 8) asks for:
exactly one wheel, a fresh venv, install, copy the tests outside the checkout, an
isolated import check and a pytest run against the installed package.

Usage::

    python tools/ci/check_wheel.py DIST_DIR [--tests tests] [--offline]

``--offline`` is for local runs only: it creates the venv with the host site
packages and installs the wheel with ``--no-deps`` so nothing is downloaded. CI
uses the default path, which installs the wheel with its ``test`` extra.

Exit codes: 0 on success, 1 on any problem (one line on stderr), 2 on a usage
error.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent

# Reuse the single implementation of the wheel-content rules.
sys.path.insert(0, str(TOOLS))
import check_wheel_contents as cwc  # noqa: E402

#: Files and directories the test suite reads from the source tree (M13 Q4).
#: CITATION.cff is needed by tests/test_release_metadata.py (INFRA-02).
COPY_FILES = ("README.md", "CHANGELOG.md", "pyproject.toml", "CITATION.cff")
# benchmarks/ is imported by tests/test_accuracy_artifacts.py at collection time.
COPY_DIRS = ("docs", "tools", "benchmarks", os.path.join("tmmax", "nk_data"))
# The legacy modules are read as source text by tests/test_no_duplicates.py
# (INFRA-04). They are copied next to nk_data but never imported: ``__init__.py``
# is deliberately not copied, so the directory is not a package and ``import
# tmmax`` keeps resolving to the wheel installed in the venv.
COPY_PACKAGE_FILES = tuple(sorted(p.name for p in (REPO / "tmmax").glob("*.py") if p.name != "__init__.py"))


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run(command, cwd, env):
    print("+", " ".join(str(part) for part in command))
    return subprocess.run(command, cwd=str(cwd), env=env, text=True)


def _copytree(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )


def _prepare_tree(root: Path, tests: Path) -> Path:
    for name in COPY_FILES:
        source = REPO / name
        if source.is_file():
            shutil.copy2(source, root / name)
    for name in COPY_DIRS:
        source = REPO / name
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            _copytree(source, target)
    package = root / "tmmax"
    package.mkdir(parents=True, exist_ok=True)
    for name in COPY_PACKAGE_FILES:
        shutil.copy2(REPO / "tmmax" / name, package / name)
    tests_target = root / tests.name
    _copytree(tests, tests_target)
    return tests_target


def _isolated_import(venv_dir: Path, cwd: Path, env) -> tuple[bool, str]:
    """Import tmmax with the isolated interpreter and prove it came from the venv.

    The installed path is read from **stdout only** (its last non-empty line), so a
    warning printed on stderr can never be mistaken for the path. On failure the
    returned message may quote stderr.
    """
    result = subprocess.run(
        [str(_venv_python(venv_dir)), "-I", "-c", "import tmmax; print(tmmax.__file__)"],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
    )
    stdout_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    stderr_lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    if result.returncode != 0:
        return False, (stderr_lines[-1] if stderr_lines else f"exit {result.returncode}")
    if not stdout_lines:
        return False, "the isolated import printed no path on stdout"
    installed = Path(stdout_lines[-1]).resolve()
    if not installed.is_relative_to(venv_dir.resolve()):
        return False, f"tmmax was imported from {installed}, outside the venv {venv_dir}"
    return True, str(installed)


def _install_and_test(wheel: Path, tests: Path, offline: bool) -> int:
    wheel = wheel.resolve()
    tests = tests.resolve()
    with tempfile.TemporaryDirectory(prefix="tmmax-wheel-") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        venv_dir = root / "venv"
        builder = venv.EnvBuilder(with_pip=True, system_site_packages=offline)
        builder.create(venv_dir)
        python = _venv_python(venv_dir)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["JAX_PLATFORMS"] = "cpu"
        env["TMMAX_TEST_INSTALLED"] = "1"

        print("+ install the wheel")
        if offline:
            install = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", str(wheel)]
        else:
            install = [str(python), "-m", "pip", "install", "--disable-pip-version-check", f"{wheel}[test]"]
        if _run(install, cwd=root, env=env).returncode != 0:
            return _fail("pip could not install the wheel")

        tests_dir = _prepare_tree(repo, tests)

        ok, path_or_error = _isolated_import(venv_dir, repo, env)
        if not ok:
            return _fail(f"the isolated import failed: {path_or_error}")
        print("+ imported tmmax from", path_or_error)

        pytest_command = [
            str(python),
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "--strict-markers",
            "--import-mode=importlib",
            "-m",
            "not slow and not network and not notebooks and not gpu",
            str(tests_dir),
        ]
        result = _run(pytest_command, cwd=repo, env=env)
        if result.returncode != 0:
            return _fail("pytest failed against the installed wheel")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist", type=Path, help="directory that contains exactly one *.whl")
    parser.add_argument("--tests", type=Path, default=Path("tests"), help="test directory to copy")
    parser.add_argument("--offline", action="store_true", help="local-only: no downloads")
    args = parser.parse_args(argv)

    wheels = sorted(args.dist.glob("*.whl"))
    if len(wheels) != 1:
        return _fail(f"expected exactly one wheel in {args.dist}, found {len(wheels)}")
    wheel = wheels[0]

    problems = cwc.check_wheel(wheel, cwc._expected_stems())
    if problems:
        return _fail(problems[0])

    return _install_and_test(wheel, args.tests, args.offline)


if __name__ == "__main__":
    raise SystemExit(main())
