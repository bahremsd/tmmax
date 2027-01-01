"""When does float32 stop being enough?"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

__all__ = ["precision_advice"]


def precision_advice(optical_thickness_m, *, order: int = 2, max_gdd_fs2=0.0, dtype=None) -> tuple[str, ...]:
    """Reasons to switch to float64 for a phase calculation (host side); an empty tuple means float32 is fine."""
    dtype = jnp.result_type(float) if dtype is None else np.dtype(dtype)
    if dtype == np.float64:
        return ()
    reasons = []
    if float(optical_thickness_m) > 50e-6:
        reasons.append(f"optical thickness {float(optical_thickness_m) * 1e6:.0f} um is above 50 um")
    if abs(float(max_gdd_fs2)) > 1000:
        reasons.append(f"|GDD| reaches {abs(float(max_gdd_fs2)):.0f} fs^2")
    if order >= 3:
        reasons.append("third and higher orders lose their digits in float32")
    return tuple(reasons)
