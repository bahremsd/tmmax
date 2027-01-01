"""``tmm(..., method="stable")``: the arguments and the result of the 1.x function, computed by the new core."""

from __future__ import annotations

import numpy as np

__all__ = ["tmm_via_core"]


def tmm_via_core(material_list, thickness_list, wavelength_arr, angle_of_incidences, coherency_list, polarization):
    """Return ``(R, T)`` of shape ``(n_angles, n_wl)``. The arguments were validated by ``tmm()``."""
    from ..api import make_stack, spectrum, tabulate

    flags = None if coherency_list is None else [bool(f) for f in np.asarray(coherency_list)]
    stack = make_stack(material_list, thickness_list, incoherent=flags)
    out = spectrum(tabulate(stack, wavelength_arr), wavelength_arr, angle_of_incidences, polarization=polarization)
    return out.R, out.T
