"""Chromatic adaptation: what a colour under one white looks like under another. Pure."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["adaptation_matrix", "chromatic_adaptation"]

_CAT = {
    "bradford": np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]),
    "cat02": np.array([[0.7328, 0.4296, -0.1624], [-0.7036, 1.6975, 0.0061], [0.0030, 0.0136, 0.9834]]),
    "von_kries": np.array([[0.40024, 0.70760, -0.08081], [-0.22630, 1.16532, 0.04570], [0.0, 0.0, 0.91822]]),
    "xyz_scaling": np.eye(3),
}


def adaptation_matrix(src_white, dst_white, *, method: str = "bradford") -> Array:
    """Matrix ``M`` with ``XYZ_new = M @ XYZ``: ``"bradford"``, ``"cat02"``, ``"von_kries"`` or ``"xyz_scaling"``."""
    if method not in _CAT:
        raise ValueError(f"method must be one of {list(_CAT)}, got {method!r}")
    src, dst = jnp.asarray(src_white), jnp.asarray(dst_white)
    M = jnp.asarray(_CAT[method], jnp.result_type(float, src, dst))
    gain = (M @ dst) / (M @ src)
    return jnp.asarray(np.linalg.inv(_CAT[method]), M.dtype) @ (gain[:, None] * M)


def chromatic_adaptation(XYZ, src_white, dst_white, *, method: str = "bradford") -> Array:
    """XYZ under ``src_white`` to the matching colour under ``dst_white``."""
    return jnp.asarray(XYZ) @ adaptation_matrix(src_white, dst_white, method=method).T
