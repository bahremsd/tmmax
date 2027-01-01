"""Exact fixture for the pre-INFRA-05 ``load_nk_data_csv`` output."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tmmax.data import load_nk_data_csv

FIXTURE_DIR = Path(__file__).with_name("data")
FIXTURES = {
    "float32": FIXTURE_DIR / "load_nk_data_csv_SiO2_f32.npy",
    "float64": FIXTURE_DIR / "load_nk_data_csv_SiO2_f64.npy",
}


def test_load_nk_data_csv_sio2_matches_pre_lazy_import_fixture():
    expected = np.load(FIXTURES[jnp.zeros(()).dtype.name])
    actual = load_nk_data_csv("SiO2")

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.array_equal(np.asarray(actual), expected)
