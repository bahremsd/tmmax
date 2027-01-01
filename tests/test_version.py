import importlib.metadata
import pathlib
import re

import pytest

import tmmax


def _tmmax_dist_matches_import():
    try:
        dist = importlib.metadata.distribution("tmmax")
    except importlib.metadata.PackageNotFoundError:
        return False
    module_path = pathlib.Path(tmmax.__file__).resolve()
    try:
        dist_files = [pathlib.Path(str(dist.locate_file(f))).resolve() for f in (dist.files or [])]
    except Exception:
        return False
    return any(f == module_path or module_path.is_relative_to(f.parent) for f in dist_files if f.name == "__init__.py")


def test_tmmax_version_format():
    assert re.match(r"^\d+\.\d+\.\d+", tmmax.__version__)


def test_tmmax_version_matches_installed_distribution():
    if not _tmmax_dist_matches_import():
        pytest.skip("tmmax import does not come from the installed tmmax distribution")
    assert tmmax.__version__ == importlib.metadata.version("tmmax")
