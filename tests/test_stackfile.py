"""Stack files and the command line (APP-02)."""

import csv
import io
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import tmmax
from tmmax.cli.main import main
from tmmax.io import stackfile as sf

yaml = pytest.importorskip("yaml")
FILES = pathlib.Path(__file__).parent / "data" / "stackfiles"
GOOD = sorted(p for p in (FILES / "good").iterdir())
EXPECTED = json.loads((FILES / "bad" / "expected.json").read_text())


@pytest.mark.parametrize("path", GOOD, ids=lambda p: p.name)
@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_round_trip(path, fmt, tmp_path):
    spec = sf.load_stack(path)
    target = tmp_path / f"copy.{fmt}"
    text = sf.dump_stack(spec, target)
    assert sf.load_stack(target) == spec and target.read_text(encoding="utf-8") == text
    assert len(sf.stack_sha256(target)) == 64


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_problems(name):
    with pytest.raises(sf.StackFileError) as error:
        sf.load_stack(FILES / "bad" / name)
    assert EXPECTED[name] in str(error.value)


def test_all_problems_at_once():
    data = yaml.safe_load((FILES / "bad" / "many.yaml").read_text())
    text = "\n".join(sf.validate_stack(data))
    for where in (
        "units.length",
        "layers[0].thickness",
        "layers[0].incoherent",
        "layers[1].material",
        "sweep.wavelength.num",
        "sweep.polarization",
        "outputs",
    ):
        assert where in text
    assert sf.validate_stack([1, 2]) == ["file: expected a table with keys, got list"]


def test_schema_agrees():
    """The JSON Schema for editors and other programs accepts and rejects the same files."""
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((pathlib.Path(sf.__file__).parent / "schema" / "stack-v1.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    check = jsonschema.Draft202012Validator(schema)
    for path in GOOD:
        check.validate(sf.read_data(path))
    for name in EXPECTED:
        assert list(check.iter_errors(sf.read_data(FILES / "bad" / name))), name


def test_arguments_in_metres():
    spec = sf.load_stack(FILES / "good" / "ar.yaml")
    args = sf.to_make_stack_args(spec)
    assert args["layers"] == ["Air", "MgF2_Dodge1984_o", 1.52, "Air"] and args["incoherent"] == [False, True]
    np.testing.assert_allclose(args["thickness"], [99.6e-9, 1e-3])
    wl, angles = sf.grids_si(spec)
    np.testing.assert_allclose(wl, np.linspace(400e-9, 800e-9, 5))
    np.testing.assert_allclose(angles, np.deg2rad([0, 30, 60]))
    assert sf.to_make_stack_args(sf.load_stack(FILES / "good" / "metal.json"))["layers"][1] == 0.15 + 3.5j


def test_run(tmp_path, capsys):
    out = tmp_path / "out.csv"
    assert main(["run", str(FILES / "good" / "ar.yaml"), "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# tmmax ") and "sha256" in text.splitlines()[0]
    rows = list(csv.DictReader(io.StringIO("\n".join(text.splitlines()[1:]))))
    assert list(rows[0]) == ["wavelength_nm", "angle_deg", "polarization", "R", "T", "A"] and len(rows) == 2 * 3 * 5
    spec = sf.load_stack(FILES / "good" / "ar.yaml")
    wl, angles = (np.array(g) for g in sf.grids_si(spec))
    s = tmmax.spectrum(tmmax.make_stack(**sf.to_make_stack_args(spec)), wl, angles, polarization="p")
    R = np.array([float(r["R"]) for r in rows if r["polarization"] == "p"]).reshape(3, 5)
    np.testing.assert_array_equal(R.astype(np.asarray(s.R).dtype), s.R)
    assert main(["run", str(FILES / "good" / "metal.json"), "--no-header"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "wavelength_um,angle_rad,polarization,R"


def test_other_commands(tmp_path, capsys):
    target = tmp_path / "new.yaml"
    assert main(["template", "-o", str(target)]) == 0 and main(["validate", str(target)]) == 0
    assert main(["template", "-o", str(target)]) == 1  # never overwrites
    assert main(["validate", str(FILES / "bad" / "typo.yaml"), str(tmp_path / "missing.yaml")]) == 1
    assert "did you mean" in capsys.readouterr().out
    assert main(["run", str(FILES / "bad" / "typo.yaml")]) == 1
    assert "thikness" in capsys.readouterr().err
    assert main(["info", "SiO2_Malitson1965"]) == 0 and "Malitson" in capsys.readouterr().out
    assert main(["info"]) == 0
    with pytest.raises(SystemExit) as error:
        main(["fly"])
    assert error.value.code == 2


def test_module_entry_point():
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    run = subprocess.run([sys.executable, "-m", "tmmax", "run", str(FILES / "good" / "bare.yaml"), "--x64"], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    assert float(run.stdout.splitlines()[2].split(",")[3]) == pytest.approx(0.04, abs=1e-15)


def test_parser_needs_no_jax():
    code = pathlib.Path(sf.__file__).read_text(encoding="utf-8")
    assert "import jax" not in code and "import numpy" not in code
