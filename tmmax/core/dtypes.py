"""Dtype helpers that follow the inputs instead of fixing a 32-bit literal.

The two pair tables are the only dtype literals in this module. Promotion uses
``jnp.result_type`` so that the result follows the arrays it is given:
float32/complex64 by default and float64/complex128 when ``jax_enable_x64`` is
on. Nothing here calls ``jax.config.update`` and nothing does I/O.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

__all__ = ["as_complex", "complex_dtype", "real_dtype"]

_REAL_TO_COMPLEX = {
    np.dtype("float32"): np.dtype("complex64"),
    np.dtype("float64"): np.dtype("complex128"),
}

_COMPLEX_TO_REAL = {value: key for key, value in _REAL_TO_COMPLEX.items()}


def real_dtype(*arrays) -> np.dtype:
    """Return the real dtype that matches the promotion of ``arrays``."""
    dtype = jnp.result_type(*arrays)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return _COMPLEX_TO_REAL.get(dtype, jnp.finfo(dtype).dtype)  # type: ignore[return-value]
    return dtype


def complex_dtype(real: np.dtype) -> np.dtype:
    """Return the complex dtype that matches the real dtype ``real``."""
    real = np.dtype(real)
    if jnp.issubdtype(real, jnp.complexfloating):
        return real
    if real in _REAL_TO_COMPLEX:
        return _REAL_TO_COMPLEX[real]  # type: ignore[return-value]
    return jnp.result_type(real, 1j)


def as_complex(x, real: np.dtype):
    """Cast ``x`` to the complex dtype that matches the real dtype ``real``."""
    return jnp.asarray(x, complex_dtype(real))
