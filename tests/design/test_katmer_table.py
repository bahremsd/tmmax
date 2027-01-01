"""Every tmmax name in the katmer migration table exists (DES-10)."""

import functools
import importlib
import re
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[2] / "docs/source/user_guide/design_vs_katmer.rst"
NAMES = sorted(set(re.findall(r"``(tmmax\.[\w.]+)", PAGE.read_text(encoding="utf-8")))) if PAGE.exists() else []


@pytest.mark.parametrize("name", NAMES)
def test_name_exists(name):
    assert functools.reduce(getattr, name.split(".")[1:], importlib.import_module("tmmax")) is not None
