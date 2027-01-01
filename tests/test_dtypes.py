"""Unit tests for ``tmmax.core.dtypes`` and the x64 dtype guarantee (#48).

The helpers follow JAX type promotion: with ``jax_enable_x64`` off a float64
input becomes float32, so float64/complex128 expectations only make sense inside
a subprocess that sets ``JAX_ENABLE_X64=1``. No test module ever calls
``jax.config.update``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tmmax.core.dtypes import as_complex, complex_dtype, real_dtype

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_x64(code: str) -> str:
    environment = dict(os.environ)
    environment["JAX_ENABLE_X64"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_real_to_complex_table():
    assert complex_dtype(np.dtype("float32")) == np.dtype("complex64")
    assert complex_dtype(np.dtype("float64")) == np.dtype("complex128")
    # A complex dtype is returned unchanged.
    assert complex_dtype(np.dtype("complex64")) == np.dtype("complex64")


def test_complex_to_real_table():
    assert real_dtype(jnp.ones(1, dtype=jnp.float32)) == np.dtype("float32")
    assert real_dtype(jnp.ones(1, dtype=jnp.complex64)) == np.dtype("float32")


def test_real_dtype_follows_the_inputs():
    assert real_dtype(jnp.float32(1.0)) == np.dtype("float32")
    # With x64 off JAX promotes a float64 literal down to float32.
    assert real_dtype(jnp.asarray(1.0)) == jnp.result_type(jnp.asarray(1.0))


def test_as_complex_keeps_float32_in_the_default_mode():
    out = as_complex(np.float32(1.0), np.dtype("float32"))
    assert out.dtype == np.dtype("complex64")


def test_x64_pairs_and_as_complex():
    stdout = _run_x64(
        """
        import numpy as np
        import jax.numpy as jnp
        from tmmax.core.dtypes import as_complex, complex_dtype, real_dtype

        assert complex_dtype(jnp.dtype("float64")) == jnp.dtype("complex128")
        assert real_dtype(jnp.ones(1, dtype=jnp.complex128)) == jnp.dtype("float64")
        assert as_complex(np.float64(1.0), np.dtype(np.float64)).dtype == np.complex128
        assert as_complex(np.float32(1.0), np.dtype(np.float32)).dtype == np.complex64
        print("x64-pairs-ok")
        """
    )
    assert "x64-pairs-ok" in stdout


def test_x64_tmm_smoke_coherent_and_incoherent():
    stdout = _run_x64(
        """
        import numpy as np
        import jax.numpy as jnp
        from tmmax.data import create_data, create_nk_list, material_distribution_to_set
        from tmmax.tmm import tmm, vectorized_coh_tmm

        material_list = ["Air", "TiO2", "SiO2"]
        thickness = jnp.asarray([100e-9])
        wavelengths = jnp.asarray([550e-9])
        angles = jnp.asarray([0.0])

        R_coh, T_coh = tmm(material_list, thickness, wavelengths, angles, polarization="s")
        assert R_coh.dtype == np.float64 and T_coh.dtype == np.float64, (R_coh.dtype, T_coh.dtype)

        R_incoh, T_incoh = tmm(
            material_list, thickness, wavelengths, angles,
            coherency_list=jnp.array([1]), polarization="s",
        )
        assert R_incoh.dtype == np.float64 and T_incoh.dtype == np.float64

        material_set, distribution = material_distribution_to_set(material_list)
        data = create_data(material_set)
        nk = create_nk_list(distribution, data, wavelengths[0])
        assert nk.dtype == np.complex128, nk.dtype
        assert data.dtype == np.float64, data.dtype
        print("x64-smoke-ok")
        """
    )
    assert "x64-smoke-ok" in stdout
