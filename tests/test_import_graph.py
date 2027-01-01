"""The compute path must not import the plotting or CSV libraries."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _loaded(stmt):
    """Import ``stmt`` in a fresh interpreter and return its top-level modules.

    The subprocess runs with the repository root as its working directory, so
    ``-c`` puts that directory first on ``sys.path`` and the checkout is imported
    even when a different ``tmmax`` is installed.  The returned file path is
    checked against the checkout by :func:`_loaded`.
    """
    code = (
        "import sys\n"
        f"{stmt}\n"
        "import tmmax\n"
        "print('MODULES ' + ' '.join(sorted({m.split('.')[0] for m in sys.modules})))\n"
        "print('FILE ' + tmmax.__file__)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    modules = None
    filename = None
    for line in result.stdout.splitlines():
        if line.startswith("MODULES "):
            modules = set(line.split()[1:])
        elif line.startswith("FILE "):
            filename = line.split(" ", 1)[1]
    assert modules is not None, result.stdout
    assert filename is not None, result.stdout
    return modules, filename


def test_import_tmmax_has_no_jax():
    modules, filename = _loaded("import tmmax")
    assert "jax" not in modules
    assert Path(filename).resolve().is_relative_to(REPO_ROOT)


def test_compute_path_has_no_plot_libs():
    for stmt in ("import tmmax.tmm", "import tmmax.analysis", "import tmmax.data"):
        modules, filename = _loaded(stmt)
        assert not {"matplotlib", "pandas"} & modules, stmt
        assert Path(filename).resolve().is_relative_to(REPO_ROOT), stmt


def test_plots_module_imports_plot_libs_lazily():
    modules, filename = _loaded("import tmmax.plots")
    assert "matplotlib" not in modules
    assert Path(filename).resolve().is_relative_to(REPO_ROOT)
