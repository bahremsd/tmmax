"""Guard that the wheel job really imports the installed package.

Only meaningful when the suite runs from outside the repository against a built
wheel (``TMMAX_TEST_INSTALLED=1``); in the source tree it is skipped.
"""

import pathlib

import pytest

import tmmax

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_imports_the_installed_package():
    if __import__("os").environ.get("TMMAX_TEST_INSTALLED") != "1":
        pytest.skip("only meaningful against an installed wheel")

    module_path = pathlib.Path(tmmax.__file__).resolve()
    assert "site-packages" in module_path.parts, f"tmmax was imported from {module_path}, not site-packages"
    assert not module_path.is_relative_to(REPO_ROOT), f"tmmax was imported from inside the repository: {module_path}"
