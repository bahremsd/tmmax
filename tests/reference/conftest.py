"""Apply the ``reference`` marker to every test under ``tests/reference/``.

The marker is declared in ``pyproject.toml`` (TEST-08 step 1).  Applying it in
one place here keeps the individual reference test modules unchanged and lets
CI select the whole suite with ``-m reference``.
"""

from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_MARKER = pytest.mark.reference


def pytest_collection_modifyitems(config, items):
    for item in items:
        if HERE in Path(str(item.fspath)).resolve().parents:
            item.add_marker(_MARKER)
