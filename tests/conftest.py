"""
conftest.py for TMMax testing suite.

TMMax: High-performance modeling of multilayer thin-film structures
using the Transfer Matrix Method (TMM) with JAX.

This file provides:
- Shared fixtures for test setup
- Autouse setup/teardown hooks
- Reference data loaders for benchmarking
- Helper functions for assertions
"""

import os
import pathlib
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
import tmmax.data

# --------------------------------------
# Hypothesis profiles (TEST-06)
# --------------------------------------
# The ``ci`` profile is repeatable (derandomize) and has no timing deadline, so a
# cold JAX compile cannot trip Hypothesis's 200 ms default.  ``nightly`` explores
# 1000 examples.  Select with ``HYPOTHESIS_PROFILE`` (default ``ci``).  This is the
# only I/O in conftest, at the test edge (allowed by guide section 8).
try:
    from hypothesis import settings as _hypothesis_settings
except ImportError:  # hypothesis is part of the test extra; tolerate its absence
    _hypothesis_settings = None
if _hypothesis_settings is not None:
    _hypothesis_settings.register_profile("ci", max_examples=50, deadline=None, derandomize=True, print_blob=True)
    _hypothesis_settings.register_profile("nightly", max_examples=1000, deadline=None)
    _hypothesis_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


# --------------------------------------
# Marker: every test under tests/properties carries ``property``
# --------------------------------------
# CI selects suites only by marker, so apply it in one place (mirrors
# ``tests/reference/conftest.py``) instead of on each test.
_PROPERTIES_DIR = pathlib.Path(__file__).resolve().parent / "properties"
_PROPERTY_MARK = pytest.mark.property


def pytest_collection_modifyitems(config, items):
    for item in items:
        if _PROPERTIES_DIR in pathlib.Path(str(item.fspath)).resolve().parents:
            item.add_marker(_PROPERTY_MARK)


@pytest.fixture(autouse=True)
def _private_user_dirs(tmp_path_factory, monkeypatch):
    """No test reads or writes the real user library or cache."""
    root = tmp_path_factory.getbasetemp() / "tmmax-user"
    monkeypatch.setenv("TMMAX_DATA_DIR", str(root / "data"))
    monkeypatch.setenv("TMMAX_CACHE_DIR", str(root / "cache"))


# --------------------------------------
# Fixtures: run a new-API test in float32 and float64 whatever JAX_ENABLE_X64 says
# --------------------------------------
class _Precision:
    """dtype names and a tolerance picker for the current precision."""

    def __init__(self, x64):
        self.x64 = x64
        self.real = np.float64 if x64 else np.float32
        self.complex = np.complex128 if x64 else np.complex64

    def tol(self, f32, x64):
        return x64 if self.x64 else f32


def _with_x64(flag):
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", flag)
    try:
        yield _Precision(flag)
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.fixture(params=[False, True], ids=["f32", "x64"])
def precision(request):
    """Run the test once in float32 and once in float64."""
    yield from _with_x64(request.param)


@pytest.fixture
def x64():
    """Run the test in float64."""
    yield from _with_x64(True)


@pytest.fixture
def f32():
    """Run the test in float32."""
    yield from _with_x64(False)


# --------------------------------------
# Fixture: private copy of the nk database
# --------------------------------------
@pytest.fixture
def nk_db(tmp_path, monkeypatch):
    """Copy the packaged nk database to ``tmp_path`` and redirect ``data.py`` to it.

    ``tmmax.data`` imports ``nk_data_dir`` by name (``from . import nk_data_dir``),
    so the module-level name in ``tmmax.data`` is the one its readers and writers
    use at call time.  It is patched here, never ``tmmax.nk_data_dir``.
    """
    src = pathlib.Path(tmmax.data.nk_data_dir)
    dst = tmp_path / "nk_data"
    shutil.copytree(src, dst)
    monkeypatch.setattr(tmmax.data, "nk_data_dir", str(dst))
    return dst


# --------------------------------------
# Session guard: the packaged nk database is read-only
# --------------------------------------
def _package_nk_snapshot():
    """Sorted ``(relative posix path, size)`` for every file under the packaged nk_data."""
    root = pathlib.Path(tmmax.__file__).resolve().parent / "nk_data"
    return sorted((path.relative_to(root).as_posix(), path.stat().st_size) for path in root.rglob("*") if path.is_file())


@pytest.fixture(scope="session", autouse=True)
def _package_data_untouched():
    """Fail the session if any test writes into ``tmmax/nk_data`` (directories are ignored)."""
    before = _package_nk_snapshot()
    yield
    after = _package_nk_snapshot()
    assert after == before, f"tmmax/nk_data changed during the test session; tests must use the nk_db fixture:\nbefore={before}\nafter={after}"


# --------------------------------------
# Fixture: Sample multilayer stack
# --------------------------------------
@pytest.fixture(scope="session")
def sample_material_list():
    """Provide a reusable sample material list for reflectivity, transmission and absorption tests."""
    material_list = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
    return material_list


@pytest.fixture(scope="session")
def sample_thickness_list():
    """Provide a reusable sample thickness list for reflectivity, transmission and absorption tests."""
    thickness_list = jnp.array([630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9])
    return thickness_list


@pytest.fixture(scope="session")
def sample_wavelength_arr():
    """Provide a reusable sample wavelength array for reflectivity, transmission and absorption tests."""
    wavelength_arr = jnp.linspace(500e-9, 700e-9, 100)
    return wavelength_arr


@pytest.fixture(scope="session")
def sample_angle_of_incidences_arr():
    """Provide a reusable sample angle of incidences array for reflectivity, transmission and absorption tests."""
    angle_of_incidences_arr = jnp.linspace(0, (70 * jnp.pi / 180), 10)
    return angle_of_incidences_arr


@pytest.fixture(scope="session")
def sample_coherency_list():
    """Provide a coherency list defining coherent/incoherent layers for integration testing."""
    return jnp.array([1, 0, 1, 0, 1, 0])


@pytest.fixture(scope="session")
def sample_thickness_list_incoherent():
    """Provide sample thicknesses for incoherent-coherent mixed stack tests."""
    return jnp.array([2000e-9, 100e-9, 2000e-9, 100e-9, 2000e-9, 100e-9])


@pytest.fixture(scope="session")
def sample_dummy_wavelengths():
    """Provide a reusable sample dummy_wavelengths for function tests."""
    dummy_wavelengths = jnp.linspace(1.5, 1.6, 100)
    return dummy_wavelengths


def dummy_material_n(wavelength_um):
    """
    Calculate refractive index for dummy material

    Args:
        wavelength_um: Wavelength in micrometers (1.5-1.6 um range)

    Returns:
        n: Refractive index
    """
    # Create a fake wavelength-dependent refractive index with some features
    n_base = 3.2
    n_peak = 0.15 * jnp.exp(-(((wavelength_um - 1.55) / 0.02) ** 2))
    n = n_base + n_peak

    return n


def dummy_material_k(wavelength_um):
    """
    Calculate extinction coefficient for dummy material

    Args:
        wavelength_um: Wavelength in micrometers (1.5-1.6 um range)

    Returns:
        k: Extinction coefficient
    """

    # Create a fake wavelength-dependent extinction coefficient
    k_base = 0.001
    k_peak = 0.0005 * jnp.exp(-(((wavelength_um - 1.53) / 0.03) ** 2))
    k = k_base + k_peak

    return k


@pytest.fixture(scope="session")
def sample_dummy_n():
    """Provide a reusable sample refractive index array for a function test."""
    dummy_wavelengths = jnp.linspace(1.5, 1.6, 100)
    dummy_n = dummy_material_n(dummy_wavelengths)
    return dummy_n


@pytest.fixture(scope="session")
def sample_dummy_k():
    """Provide a reusable sample extinction coefficient for a function test."""
    dummy_wavelengths = jnp.linspace(1.5, 1.6, 100)
    dummy_k = dummy_material_k(dummy_wavelengths)
    return dummy_k
