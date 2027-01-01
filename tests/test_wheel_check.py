"""Tests for ``tools/check_wheel_contents.py`` on fake wheels.

Expected material names come from ``tools/expected_materials.txt``; the fake
wheels are built in ``tmp_path`` so this never touches the real package.
"""

import zipfile
from pathlib import Path

import check_wheel_contents as cwc

EXPECTED = [
    line.strip() for line in (Path(cwc.__file__).resolve().parent / "expected_materials.txt").read_text(encoding="utf-8").splitlines() if line.strip()
]


def _write_wheel(tmp_path, names, filename="tmmax-0.0.0-py3-none-any.whl"):
    wheel = tmp_path / filename
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tmmax-0.0.0.dist-info/METADATA", "Name: tmmax\n")
        for name in names:
            archive.writestr(name, b"data")
    return wheel


def _complete_names():
    names = [f"tmmax/nk_data/numpy/{stem}.npy" for stem in EXPECTED]
    names += [f"tmmax/nk_data/csv/{stem}.csv" for stem in EXPECTED]
    return names


def test_clean_wheel_returns_zero(tmp_path, capsys):
    wheel = _write_wheel(tmp_path, _complete_names())
    assert cwc.main([str(wheel)]) == 0
    assert "ok:" in capsys.readouterr().out


def test_dummy_entry_fails(tmp_path, capsys):
    names = _complete_names() + ["tmmax/nk_data/numpy/dummy_material.npy"]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "ships a dummy entry" in capsys.readouterr().err


def test_tests_entry_fails(tmp_path, capsys):
    names = _complete_names() + ["tests/test_something.py"]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "ships a test file entry" in capsys.readouterr().err


def test_nested_tests_entry_fails(tmp_path, capsys):
    names = _complete_names() + ["tmmax/tests/test_x.py"]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "ships a test file entry" in capsys.readouterr().err


def test_stray_file_under_nk_data_fails(tmp_path, capsys):
    names = _complete_names() + ["tmmax/nk_data/numpy/foo.tmp"]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "stray file under tmmax/nk_data" in capsys.readouterr().err


def test_pycache_entry_fails(tmp_path, capsys):
    names = _complete_names() + ["tmmax/__pycache__/tmm.cpython-312.pyc"]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "ships a __pycache__ entry" in capsys.readouterr().err


def test_missing_material_fails(tmp_path, capsys):
    missing = EXPECTED[0]
    names = [name for name in _complete_names() if Path(name).stem != missing]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "missing expected materials" in capsys.readouterr().err


def test_extra_material_fails(tmp_path, capsys):
    names = _complete_names()
    names += [
        "tmmax/nk_data/numpy/NotARealMaterial.npy",
        "tmmax/nk_data/csv/NotARealMaterial.csv",
    ]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "unexpected extra materials" in capsys.readouterr().err


def test_csv_numpy_stem_mismatch_fails(tmp_path, capsys):
    names = _complete_names()
    mismatch = f"tmmax/nk_data/csv/{EXPECTED[0]}.csv"
    names = [name for name in names if name != mismatch]
    wheel = _write_wheel(tmp_path, names)
    assert cwc.main([str(wheel)]) == 1
    assert "csv/numpy stems differ" in capsys.readouterr().err


def test_no_matching_wheel_fails(tmp_path, capsys):
    missing = tmp_path / "does-not-exist-*.whl"
    assert cwc.main([str(missing)]) == 1
    assert "no wheel matched" in capsys.readouterr().err
