"""Every claim points at a test that exists."""

import ast
import pathlib

from tests.advanced.claims import CLAIMS

TESTS = pathlib.Path(__file__).resolve().parents[1]


def test_claims_name_real_tests():
    for module in CLAIMS.values():
        for target in module.values():
            path, _, name = target.partition("::")
            tree = ast.parse((TESTS / path).read_text(encoding="utf-8"))
            assert not name or name in {f.name for f in tree.body if isinstance(f, ast.FunctionDef)}, target
