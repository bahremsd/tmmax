"""A beam path as a chain of elements: phases add, powers multiply.

Works on ``Dispersion`` and ``PhaseDerivatives``. Echoes between separate elements are not included; they arrive later than the pulse.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .dispersion import Dispersion
from .phase import PhaseDerivatives

__all__ = ["angle_average", "bounces", "check_same_grid", "coated_plate_transmission", "combine"]

_ADD = ("phase", "gd", "gdd", "tod", "fod")


def _wrap(phase):
    return jnp.angle(jnp.exp(1j * phase))


def bounces(d, n: int):
    """``n`` equal passes or reflections."""
    values = {name: None if getattr(d, name) is None else n * getattr(d, name) for name in _ADD}
    values["phase"] = _wrap(values["phase"])
    return d._replace(**values, power=d.power**n)


def combine(*parts):
    """One pass through all elements. An order that is missing in one part is missing in the sum."""
    first = next((p for p in parts if isinstance(p, Dispersion)), parts[0])
    values = {}
    for name in _ADD:
        columns = [getattr(p, name) for p in parts]
        values[name] = None if any(c is None for c in columns) else sum(columns)
    values["phase"] = _wrap(values["phase"])
    power = parts[0].power
    for p in parts[1:]:
        power = power * p.power
    return first._replace(**values, power=power)


def coated_plate_transmission(front: Dispersion, plate: PhaseDerivatives, back: Dispersion) -> Dispersion:
    """The directly transmitted pulse of a thick plate with two coatings.

    ``front``: transmission of the first coating with the plate as exit medium. ``back``: transmission of the second coating with the plate as
    incidence medium. For oblique light give all three the same in-plane wavevector (``xi``).
    """
    return combine(front, plate, back)


def angle_average(d: Dispersion, *, weights=None) -> Dispersion:
    """Weighted mean over the angle axis, for a slightly convergent beam. ``phase`` is the phase of the mean direction vector."""
    n = d.gd.shape[0]
    w = jnp.full(n, 1 / n) if weights is None else jnp.asarray(weights) / jnp.sum(jnp.asarray(weights))
    mean = lambda x: jnp.tensordot(w, x, axes=(0, 0))[None]  # noqa: E731
    out = jax.tree_util.tree_map(mean, d._replace(omega=None, wavelength=None))
    return out._replace(omega=d.omega, wavelength=d.wavelength, phase=jnp.angle(mean(jnp.exp(1j * d.phase))))


def check_same_grid(*parts, rtol: float = 1e-9) -> None:
    """Raise if two elements were calculated on different frequencies (host side)."""
    grids = [np.asarray(p.omega) for p in parts if isinstance(p, Dispersion)]
    for g in grids[1:]:
        if g.shape != grids[0].shape or not np.allclose(g, grids[0], rtol=rtol, atol=0):
            raise ValueError("the elements were calculated on different frequency grids")
