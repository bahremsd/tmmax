"""Meta tests: manifest schema, provenance, size, coverage and determinism."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _contract import MANIFEST_PATH, content_hash, load_case, load_manifest
from known_bugs import KNOWN_BUGS

from golden.cases import CASES_BY_ID, MATERIALS, NK_FILES, PUBLIC_FUNCTIONS

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = Path(__file__).resolve().parents[1]
GOLDEN_DIR = MANIFEST_PATH.parent
MAX_BYTES = 2 * 1024 * 1024

PROVENANCE_KEYS = {
    "why",
    "source_local_sha",
    "upstream_label",
    "python",
    "numpy",
    "jax",
    "jaxlib",
    "backend",
    "x64",
    "byrnes_tmm",
    "nk_sha256",
    "created",
}
CASE_KEYS = {
    "function",
    "status",
    "fixed_in",
    "bug_id",
    "n_layers",
    "rng",
    "arrays",
    "content_sha256",
}


@pytest.fixture(scope="module")
def manifest():
    if not MANIFEST_PATH.exists():
        pytest.skip("TEST-01 golden data is not recorded yet")
    return load_manifest()


def test_provenance_schema_and_baseline(manifest):
    provenance = manifest["provenance"]
    assert PROVENANCE_KEYS <= set(provenance)
    assert provenance["upstream_label"] == "dc4b904"
    assert provenance["source_local_sha"] == ("72617e8040987cd22566cb9c4d79432e4e1a599e")
    assert provenance["byrnes_tmm"] == "0.2.0"
    assert provenance["x64"] is False


def test_case_schema_and_hashes(manifest):
    assert manifest["cases"]
    for case_id, meta in manifest["cases"].items():
        assert CASE_KEYS <= set(meta), case_id
        assert meta["status"] in {"ok", "known_bug", "fixed_in"}, case_id
        assert meta["content_sha256"] == content_hash(load_case(case_id)), case_id


def test_nk_files_unchanged(manifest):
    digest = hashlib.sha256()
    for relative in sorted(NK_FILES):
        digest.update(relative.encode("utf-8"))
        digest.update((REPO_ROOT / relative).read_bytes())
    assert digest.hexdigest() == manifest["provenance"]["nk_sha256"]


def test_total_size_under_two_megabytes():
    total = sum(path.stat().st_size for path in GOLDEN_DIR.rglob("*") if path.is_file())
    assert total < MAX_BYTES, f"golden directory is {total} bytes"


def test_every_known_bug_has_an_id_and_a_reference(manifest):
    for case_id, meta in manifest["cases"].items():
        if meta["status"] != "known_bug":
            continue
        assert meta["bug_id"] in KNOWN_BUGS, case_id
        arrays = load_case(case_id)
        assert "ref_R" in arrays and "ref_T" in arrays, case_id


def test_every_public_function_has_a_case():
    covered = {case.function for case in CASES_BY_ID.values()}
    assert set(PUBLIC_FUNCTIONS) <= covered


def test_g9_covers_all_thirty_five_materials(manifest):
    assert len(MATERIALS) == 35
    case = CASES_BY_ID["G9_materials"]
    assert len(case.params["materials"]) == 35
    arrays = load_case("G9_materials")
    assert arrays["R"].shape[0] == 35


def test_manifest_case_ids_match_the_case_list(manifest):
    assert set(manifest["cases"]) == set(CASES_BY_ID)


@pytest.mark.slow
def test_content_hashes_are_stable_across_hash_seeds():
    code = (
        "import json;"
        "from _contract import content_hash, load_case, load_manifest;"
        "m = load_manifest();"
        "print(json.dumps({c: content_hash(load_case(c)) for c in m['cases']}, sort_keys=True))"
    )
    outputs = []
    for seed in ("0", "4242"):
        environment = dict(os.environ)
        environment["PYTHONHASHSEED"] = seed
        environment["PYTHONPATH"] = str(TESTS_DIR) + os.pathsep + environment.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env=environment,
            check=True,
        )
        outputs.append(json.loads(result.stdout))
    assert outputs[0] == outputs[1]


def test_fixed_in_cases_are_named_in_the_changelog(manifest):
    from test_changelog import (
        CHANGELOG_PATH,
        _iter_cases,
        _release_version,
        changelog_problems,
    )

    import tmmax

    problems = changelog_problems(
        list(_iter_cases(manifest)),
        CHANGELOG_PATH.read_text(encoding="utf-8"),
        _release_version(tmmax.__version__),
    )
    assert problems == []
