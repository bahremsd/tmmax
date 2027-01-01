"""Tests for the host-side material tables and the legacy ``create_data`` path (PERF-01).

Expected values come from the unchanged public helpers (``load_nk_data_numpy``
plus ``prepare_material_data`` rebuild exactly the old ``create_data`` body), from
a recorded golden file, from the Fresnel formula, or from numbers this test file
writes itself.  No test writes into ``tmmax/nk_data``: every write goes to a
``tmp_path`` copy reached through ``tmmax.data.nk_data_dir``.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "data"
SEVEN_MATERIALS = ["Air", "Y2O3", "TiO2", "SiO2", "ITO", "Ge", "Al2O3"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _child_env(extra=None):
    """Environment for a child process that imports this checkout's tmmax."""
    environment = dict(os.environ)
    roots = [str(REPO_ROOT), str(REPO_ROOT / "tests")]
    environment["PYTHONPATH"] = os.pathsep.join(roots + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
    if extra:
        environment.update(extra)
    return environment


def _run_child(code, extra_env=None):
    """Run ``code`` in a child interpreter and return ``(stdout, tmmax.__file__)``."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=_child_env(extra_env),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    return payload, payload["tmmax_file"]


def _assert_same_package(child_file):
    import tmmax

    assert pathlib.Path(child_file).resolve() == pathlib.Path(tmmax.__file__).resolve()


@pytest.fixture
def nk_copy(tmp_path, monkeypatch):
    """A private copy of the packaged database, wired into ``tmmax.data``."""
    import tmmax.data

    destination = tmp_path / "nk_data"
    shutil.copytree(pathlib.Path(tmmax.data.nk_data_dir), destination)
    monkeypatch.setattr(tmmax.data, "nk_data_dir", str(destination))
    from tmmax._tables import _clear_tables

    _clear_tables()
    yield destination
    _clear_tables()


# ---------------------------------------------------------------------------
# step 2: the private NumPy layer
# ---------------------------------------------------------------------------


def test_file_key_carries_file_identity(nk_copy):
    """``_file_key`` holds the path and the stat identity, so a rewrite misses."""
    from tmmax._tables import _file_key

    path = nk_copy / "numpy" / "TiO2.npy"
    stat = path.stat()
    key = _file_key("TiO2", str(nk_copy))
    assert key[0] == "TiO2"
    assert key[1] == os.path.abspath(str(path))
    assert key[2] == stat.st_mtime_ns
    assert key[3] == stat.st_size
    assert len(key) == 4


def test_load_table_reports_missing_and_corrupt(tmp_path):
    """A missing file raises ``FileNotFoundError``; a corrupt one raises ``IOError``."""
    from tmmax._tables import _file_key, _load_table

    with pytest.raises(FileNotFoundError) as missing:
        _file_key("no_such_material", str(tmp_path))
    assert "No data found for material 'no_such_material'" in str(missing.value)

    numpy_dir = tmp_path / "numpy"
    numpy_dir.mkdir()
    corrupt = numpy_dir / "Ge.npy"
    corrupt.write_bytes(b"not a numpy file")
    stat = corrupt.stat()
    with pytest.raises(IOError) as broken:
        _load_table("Ge", str(corrupt), stat.st_mtime_ns, stat.st_size)
    assert str(broken.value).startswith("An error occurred while loading data for 'Ge':")


def test_cached_arrays_are_read_only(nk_copy):
    """Both cache layers hand out read-only NumPy arrays."""
    from tmmax._tables import _file_key, _load_table, _padded_stack

    key = (_file_key("TiO2", str(nk_copy)),)
    table = _load_table(*key[0])
    stack = _padded_stack(key, "float32")
    for array in (table, stack):
        assert isinstance(array, np.ndarray)
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array.flat[0] = 1.0


def test_padded_stack_pads_with_the_last_column(nk_copy):
    """Shorter tables repeat their last wavelength/n/k column."""
    from tmmax._tables import _file_key, _padded_stack

    key = (_file_key("TiO2", str(nk_copy)), _file_key("SiO2", str(nk_copy)))
    stack = _padded_stack(key, "float32")
    source = np.load(nk_copy / "numpy" / "SiO2.npy").astype(np.float32)
    width = stack.shape[2]
    assert stack.shape[:2] == (2, 3)
    assert width >= source.shape[1]
    assert np.array_equal(stack[1, 0, : source.shape[1]], source[0] * np.float32(1e-6))
    assert np.array_equal(stack[1, 1:, : source.shape[1]], source[1:])
    for row in (0, 1, 2):
        padded = stack[1, row, source.shape[1] :]
        assert np.all(padded == stack[1, row, source.shape[1] - 1])


# ---------------------------------------------------------------------------
# step 3: create_data is bit-identical to the old body
# ---------------------------------------------------------------------------

_SUBSET_CHILD = """
import json
import numpy as np
import tmmax
from golden.cases import CREATE_DATA_SUBSETS
from tmmax.data import create_data, load_nk_data_numpy, prepare_material_data

payload = {"tmmax_file": str(tmmax.__file__), "labels": {}}
for label, names in CREATE_DATA_SUBSETS.items():
    tables = [load_nk_data_numpy(name) for name in names]
    max_dim = max((int(np.shape(t)[1]) for t in tables), default=0)
    reference = np.asarray(prepare_material_data(tables, len(tables), max_dim))
    new = np.asarray(create_data(list(names)))
    payload["labels"][label] = {
        "shape": list(new.shape),
        "dtype": str(new.dtype),
        "reference_dtype": str(reference.dtype),
        "reference_shape": list(reference.shape),
        "equal": bool(np.array_equal(new, reference)),
    }
print(json.dumps(payload))
"""


_GOLDEN_CHILD = """
import json
import numpy as np
import tmmax
from golden.cases import CREATE_DATA_SUBSETS
from tmmax.data import create_data

golden = np.load("tests/golden/data/L_create_data_subsets.npz")
payload = {"tmmax_file": str(tmmax.__file__), "labels": {}}
for label, names in CREATE_DATA_SUBSETS.items():
    payload["labels"][label] = bool(np.array_equal(
        np.asarray(create_data(list(names))), np.asarray(golden[label])
    ))
print(json.dumps(payload))
"""


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "x64"])
def test_create_data_bit_identical(x64):
    """``create_data`` reproduces the old body exactly, x64 off and on.

    The reference is the old code path rebuilt from the unchanged public helpers:
    ``load_nk_data_numpy`` per name, then ``prepare_material_data`` with the longest
    table, exactly as ``create_data`` did before PERF-01.
    """
    from golden.cases import CREATE_DATA_SUBSETS

    payload, child_file = _run_child(_SUBSET_CHILD, {"JAX_ENABLE_X64": "1" if x64 else "0"})
    _assert_same_package(child_file)

    expected_dtype = "float64" if x64 else "float32"
    assert set(payload["labels"]) == set(CREATE_DATA_SUBSETS)
    for label, record in payload["labels"].items():
        assert record["dtype"] == expected_dtype, label
        assert record["reference_dtype"] == expected_dtype, label
        assert record["shape"] == record["reference_shape"], label
        assert record["equal"] is True, label

    # float32 golden comparison (child A): the recorded output of the OLD code.
    # A missing golden file must fail the test, never be skipped.
    if not x64:
        golden_path = GOLDEN_DIR / "L_create_data_subsets.npz"
        assert golden_path.is_file(), (
            f"missing recorded golden {golden_path}; record it from 72617e8 (recorded by the owner, see PERF-01 in the roadmap)"
        )
        golden_child, golden_file = _run_child(_GOLDEN_CHILD, {"JAX_ENABLE_X64": "0"})
        _assert_same_package(golden_file)
        for label in CREATE_DATA_SUBSETS:
            assert golden_child["labels"][label] is True, label


def test_create_data_returns_fresh_device_array():
    """Two calls give two device arrays; only the host table is cached."""
    import jax

    from tmmax.data import create_data

    first = create_data(SEVEN_MATERIALS)
    second = create_data(SEVEN_MATERIALS)
    assert isinstance(first, jax.Array)
    assert first is not second
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


def test_empty_material_set_shape():
    """An empty set gives shape ``(0, 3, 0)``, as before PERF-01."""
    import jax.numpy as jnp

    from tmmax.data import create_data

    empty = create_data([])
    assert empty.shape == (0, 3, 0)
    assert empty.size == 0
    assert empty.dtype == jnp.zeros(()).dtype


# ---------------------------------------------------------------------------
# step 5: deterministic material order
# ---------------------------------------------------------------------------

_ORDER_CHILD = """
import json
import numpy as np
import tmmax
from tmmax.data import material_distribution_to_set

names, indices = material_distribution_to_set(
    ["SiO2", "TiO2", "Al2O3", "ITO", "Ge", "MgF2", "Air", "SiO2"]
)
print(json.dumps({
    "tmmax_file": str(tmmax.__file__),
    "names": names,
    "indices": np.asarray(indices).tolist(),
}))
"""


def test_order_deterministic():
    """Five hash seeds give the same first-appearance order and indices."""
    outputs = []
    for seed in ("0", "1", "2", "3", "4"):
        payload, child_file = _run_child(_ORDER_CHILD, {"PYTHONHASHSEED": seed})
        _assert_same_package(child_file)
        outputs.append((payload["names"], payload["indices"]))

    expected_names = ["SiO2", "TiO2", "Al2O3", "ITO", "Ge", "MgF2", "Air"]
    expected_indices = [0, 1, 2, 3, 4, 5, 6, 0]
    for names, indices in outputs:
        assert names == expected_names
        assert indices == expected_indices
    assert len(set(map(str, outputs))) == 1


def test_order_is_first_appearance_in_process():
    """The guide's worked example: duplicates drop out, order is kept."""
    from tmmax.data import material_distribution_to_set

    material_set, distribution = material_distribution_to_set(["Air", "TiO2", "SiO2", "TiO2"])
    assert material_set == ["Air", "TiO2", "SiO2"]
    assert np.asarray(distribution).tolist() == [0, 1, 2, 1]


# ---------------------------------------------------------------------------
# step 6: the cache sees a rewrite; clear_table_cache is public
# ---------------------------------------------------------------------------


def _write_table(root, name, table):
    path = pathlib.Path(root) / "numpy" / f"{name}.npy"
    np.save(path, table)
    return path


def test_cache_sees_overwrite(nk_copy):
    """A rewritten file with a new mtime is reloaded, even at the same byte size."""
    from tmmax.data import create_data

    path = nk_copy / "numpy" / "TiO2.npy"
    original = np.load(path).copy()
    size_before = path.stat().st_size
    before = np.asarray(create_data(["TiO2", "SiO2"]))

    new_n, new_k = 2.25, 0.0
    rewritten = original.copy()
    rewritten[1, 0] = new_n
    rewritten[2, 0] = new_k
    _write_table(nk_copy, "TiO2", rewritten)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert path.stat().st_size == size_before

    after = np.asarray(create_data(["TiO2", "SiO2"]))
    assert before.dtype == after.dtype
    assert after[0, 1, 0] == np.array(new_n, dtype=after.dtype)
    assert after[0, 2, 0] == np.array(new_k, dtype=after.dtype)
    assert after[0, 1, 0] != before[0, 1, 0]

    # A shorter table also changes the padded width (st_size differs).
    shorter = rewritten[:, :50]
    _write_table(nk_copy, "TiO2", shorter)
    shortened = np.asarray(create_data(["TiO2"]))
    assert shortened.shape == (1, 3, 50)


def test_mtime_miss(nk_copy):
    """Touching a file misses the file cache exactly once per reload."""
    import tmmax._tables as tables
    from tmmax.data import create_data

    create_data(["TiO2", "SiO2"])
    misses = tables._load_table.cache_info().misses

    path = nk_copy / "numpy" / "TiO2.npy"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2 * 10**9))

    before_values = np.asarray(create_data(["TiO2", "SiO2"]))
    assert tables._load_table.cache_info().misses == misses + 1
    after_values = np.asarray(create_data(["TiO2", "SiO2"]))
    np.testing.assert_array_equal(before_values, after_values)
    assert tables._load_table.cache_info().misses == misses + 1


def test_clear_table_cache_is_public_and_empty():
    """``clear_table_cache`` is importable from ``tmmax.data`` and empties both caches."""
    import inspect

    import tmmax._tables as tables
    from tmmax.data import clear_table_cache, create_data

    assert list(inspect.signature(clear_table_cache).parameters) == []
    create_data(["TiO2"])
    assert tables._load_table.cache_info().currsize > 0
    clear_table_cache()
    assert tables._load_table.cache_info().currsize == 0
    assert tables._padded_stack.cache_info().currsize == 0


def test_add_material_then_tmm_uses_new_values(nk_copy):
    """A rewrite within the same timestamp tick is picked up (the stale-cache trap).

    The expected reflectance is the normal-incidence Fresnel value for the exit
    half-space, ``((n0 - n) / (n0 + n)) ** 2``; the incidence index ``n0`` is the
    packaged ``Air`` value at 550 nm read from the data file with ``np.interp``, never
    ``tmm`` or ``create_data`` output.
    """
    import jax.numpy as jnp

    from tmmax.data import add_material_to_nk_database, create_data
    from tmmax.tmm import tmm

    name = "dummy_material"
    # ``add_material_to_nk_database`` takes wavelengths in MICROMETRES (the CSV header
    # it writes is ``wavelength_in_um``); 0.5/0.55/0.6 um covers 550 nm.
    wavelength_um = jnp.asarray([0.5, 0.55, 0.6])
    zeros = jnp.zeros(3, dtype=wavelength_um.dtype)
    n1, n2 = 1.30, 2.10

    air = np.load(nk_copy / "numpy" / "Air.npy").astype(np.float64)
    n0 = float(np.interp(550e-9, air[0] * 1e-6, air[1]))

    def write(index):
        add_material_to_nk_database(
            wavelength_arr=wavelength_um,
            refractive_index_arr=jnp.full(3, index, dtype=wavelength_um.dtype),
            extinction_coeff_arr=zeros,
            material_name=name,
        )

    material_list = ["Air", "Air", name]
    thickness = jnp.asarray([100e-9])
    angles = jnp.asarray([0.0])
    medium = jnp.asarray([550e-9])

    write(n1)
    first_r, first_t = tmm(material_list, thickness, medium, angles, polarization="s")
    first_r = float(np.asarray(first_r)[0, 0])

    npy_path = nk_copy / "numpy" / f"{name}.npy"
    recorded_ns = npy_path.stat().st_mtime_ns
    recorded_size = npy_path.stat().st_size

    write(n2)
    os.utime(npy_path, ns=(recorded_ns, recorded_ns))
    assert npy_path.stat().st_mtime_ns == recorded_ns
    assert npy_path.stat().st_size == recorded_size

    second_r, second_t = tmm(material_list, thickness, medium, angles, polarization="s")
    second_r = float(np.asarray(second_r)[0, 0])

    expected = ((n0 - n2) / (n0 + n2)) ** 2
    stale = ((n0 - n1) / (n0 + n1)) ** 2
    assert abs(second_r - expected) < 1e-6, (second_r, expected)
    assert abs(second_r - stale) > 1e-3, (second_r, stale)
    assert abs(first_r - stale) < 1e-6, (first_r, stale)
    assert abs(float(np.asarray(second_t)[0, 0]) - (1.0 - expected)) < 1e-6

    # The table itself carries the new index as well (dtype follows the process).
    assert np.asarray(create_data([name]))[0, 1, 0] == np.array(n2, dtype=wavelength_um.dtype)

    # Nothing was written into the packaged database.
    import tmmax

    package_data = pathlib.Path(tmmax.__file__).resolve().parent / "nk_data"
    assert list(package_data.rglob(f"{name}*")) == []


# ---------------------------------------------------------------------------
# error messages keep the loader's text (INFRA-04) and the cache is fast
# ---------------------------------------------------------------------------


def test_missing_material_raises_the_loader_error():
    """An unknown name raises the same ``FileNotFoundError`` and message as before."""
    from tmmax.data import create_data, load_nk_data_numpy

    with pytest.raises(FileNotFoundError) as loader:
        load_nk_data_numpy("no_such_material")
    with pytest.raises(FileNotFoundError) as new:
        create_data(["no_such_material"])
    assert str(new.value) == str(loader.value)
    assert "No data found for material 'no_such_material'" in str(new.value)
    assert "No such file" not in str(new.value)


def test_corrupt_file_raises_ioerror(nk_copy):
    """A corrupt table raises ``IOError``/``OSError`` with the loader's prefix."""
    from tmmax.data import create_data, load_nk_data_numpy

    path = nk_copy / "numpy" / "Ge.npy"
    path.write_bytes(b"not a numpy file")

    with pytest.raises(OSError) as loader:
        load_nk_data_numpy("Ge")
    with pytest.raises(IOError) as new:
        create_data(["Ge"])
    assert type(new.value) is type(loader.value)
    assert str(new.value).startswith("An error occurred while loading data for 'Ge':")


def test_empty_table_file_raises_valueerror(nk_copy):
    """An empty table raises the loader's ``ValueError``."""
    from tmmax.data import create_data, load_nk_data_numpy

    np.save(nk_copy / "numpy" / "Ge.npy", np.zeros((3, 0), dtype=np.float32))

    with pytest.raises(ValueError) as loader:
        load_nk_data_numpy("Ge")
    with pytest.raises(ValueError) as new:
        create_data(["Ge"])
    assert str(new.value) == str(loader.value)


def test_speed_ratio(nk_copy):
    """The cached call is at least 5x faster than a cold one; ratio only, no absolute time."""
    import time

    from tmmax.data import clear_table_cache, create_data

    def timed():
        start = time.perf_counter()
        create_data(SEVEN_MATERIALS).block_until_ready()
        return time.perf_counter() - start

    cold = []
    for _ in range(3):
        clear_table_cache()
        cold.append(timed())

    create_data(SEVEN_MATERIALS).block_until_ready()
    warm = [timed() for _ in range(7)]

    assert min(cold) >= 5 * min(warm), (min(cold), min(warm))
