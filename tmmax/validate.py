"""Edge validation of the new API: concrete values only, never called from traced code.

``make_stack`` runs the stack checks. ``spectrum`` is pure and cannot raise on values, so call
:func:`check_inputs` once before a ``jit`` loop, or wrap a function with :func:`checked`.
"""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from .materials import Gridded, in_range, is_material, nk
from .materials.index import suggest_names

__all__ = [
    "MaterialRangeWarning",
    "UnknownMaterialError",
    "check_incidence",
    "check_inputs",
    "check_layer_item",
    "check_stack_args",
    "check_stack_grid",
    "checked",
    "range_messages",
    "suggest",
    "unit_hint",
]

# Heuristic limits of the unit hints, in metres and radians.
MAX_WAVELENGTH_M = 1e-2
MAX_THICKNESS_M = 1e-1
MAX_ANGLE_RAD = math.pi / 2 + 1e-6
_NM_FROM = 100.0  # larger numbers are read as nm, smaller ones as µm
#: Measured tables may hold a tiny negative k (CdS); only a clearly negative k is gain.
GAIN_NOISE = 1e-6


class UnknownMaterialError(ValueError):
    """A material name that no library knows."""


def unit_hint(name: str, values, kind: str) -> str | None:
    """A friendly sentence when ``values`` look like nm, µm or degrees; ``None`` when they look fine.

    ``kind`` is ``"wavelength"``, ``"thickness"`` or ``"angle"``.
    """
    values = np.asarray(values, float)
    if values.size == 0 or not np.isfinite(values).all():
        return None
    top = float(np.abs(values).max())
    if kind == "angle":
        if top <= MAX_ANGLE_RAD:
            return None
        return f"{name} look like degrees (largest value {top:g}); tmmax uses radians - use jnp.deg2rad(...)"
    if top <= (MAX_WAVELENGTH_M if kind == "wavelength" else MAX_THICKNESS_M):
        return None
    unit, factor = ("nm", "e-9") if _NM_FROM <= top else ("µm", "e-6")
    code = "nm" if unit == "nm" else "um"
    return f"{name} {top:g} looks like {unit}; tmmax uses metres - use {top:g}{factor} or {top:g}*tmmax.units.{code}"


def suggest(name: str, known, n: int = 3) -> str:
    """``"Did you mean: 'TiO2'?"`` or an empty string."""
    hits = suggest_names(name, known, n, cutoff=0.6)
    return f"Did you mean: {', '.join(map(repr, hits))}?" if hits else ""


def check_layer_item(item, position: int) -> None:
    """``layers`` items are names, numbers or materials."""
    number = isinstance(item, (int, float, complex, np.number)) and not isinstance(item, bool)
    if not (isinstance(item, str) or number or is_material(item) or (hasattr(item, "ndim") and item.ndim == 0)):
        raise TypeError(f"layers[{position}] is a {type(item).__name__}; expected a material name, a number or a Material")


def check_stack_args(n_media: int, thickness, incoherent, *, unit_hints: bool = True) -> None:
    """Shapes and values of ``make_stack`` arguments."""
    if n_media < 2:
        raise ValueError(f"layers needs at least the incidence and the exit medium, got {n_media} item(s)")
    if isinstance(thickness, jax.core.Tracer):
        raise TypeError(
            "make_stack reads names and values, so it cannot run inside jit, vmap or grad; build the stack once and "
            "use stack.with_thickness(...) or stack.with_materials(...) inside"
        )
    d = np.asarray(thickness)
    n = n_media - 2
    if d.ndim != 1 or d.shape[0] != n:
        raise ValueError(f"thickness must be 1-D with one value per layer: {n_media} media have {n} layer(s), got shape {d.shape}")
    if not np.isfinite(d).all():
        raise ValueError(f"thickness must be finite; got {d[~np.isfinite(d)][0]} at index {np.argmin(np.isfinite(d))}")
    if (d < 0).any():
        i = int(np.argmax(d < 0))
        raise ValueError(f"thickness must be >= 0; got {d[i]:g} at index {i}. Zero is allowed")
    hint = unit_hint("thickness", d, "thickness") if unit_hints else None
    if hint:
        raise ValueError(hint)
    if incoherent is not None and len(incoherent) not in (0, n):
        raise ValueError(f"incoherent must have one flag per layer ({n}), got {len(incoherent)}")


def check_incidence(n0, angles=None, xi=None) -> None:
    """The incidence medium must be lossless at oblique angles, and must not have gain."""
    if angles is not None and xi is not None:
        raise ValueError("give angles or xi, not both")
    k0 = np.imag(np.asarray(n0))
    if (k0 < -GAIN_NOISE).any():
        raise ValueError("gain in the incidence medium is not supported; put the gain medium in a layer")
    oblique = angles is not None and (np.asarray(angles) != 0).any()
    if (k0 > 0).any() and oblique:
        raise ValueError(
            "The incidence medium absorbs. A real oblique angle is ambiguous here; "
            "give xi explicitly (real xi = n0*sin(theta0)) or use a lossless incidence medium."
        )


class MaterialRangeWarning(UserWarning):
    """A material table does not cover all wavelengths."""


def range_messages(stack, wavelengths) -> list[str]:
    """One message for every material whose table ends inside ``wavelengths`` (host side). Air has nothing to lose and is left out."""
    wl, messages = np.atleast_1d(np.asarray(wavelengths, float)), []
    for i in sorted(set(np.asarray(stack.layout).ravel().tolist())):
        material = stack.materials[i]
        outside = ~np.asarray(in_range(material, jnp.asarray(wl)))
        gas = hasattr(material, "n") and hasattr(material, "k") and np.allclose(material.n, 1, atol=1e-3) and np.allclose(material.k, 0)
        if outside.any() and not gas:
            name = getattr(getattr(material, "meta", None), "name", "") or f"material {i}"
            messages.append(f"{name} has no data at {wl[outside].min() * 1e9:.0f} to {wl[outside].max() * 1e9:.0f} nm; the nearest value is used")
    return messages


def check_inputs(stack, wavelengths, angles=None, *, xi=None, polarization="s", unit_hints=True) -> None:
    """Pre-flight check of the arguments of ``spectrum`` with concrete arrays. Raises, never returns a value.

    Warns with :class:`MaterialRangeWarning` when a material table does not cover the wavelengths.
    """
    from .core import normalize_polarization

    wl = np.atleast_1d(np.asarray(wavelengths))
    if wl.ndim != 1 or not np.isfinite(wl).all() or (wl <= 0).any():
        raise ValueError("wavelengths must be 1-D, finite and > 0 (metres)")
    if unit_hints:
        hint = unit_hint("wavelength", wl, "wavelength")
        if hint:
            raise ValueError(hint)
    if angles is not None:
        theta = np.atleast_1d(np.asarray(angles))
        hint = unit_hint("angles", theta, "angle") if unit_hints else None
        if hint:
            raise ValueError(hint)
        if not np.isfinite(theta).all() or (theta < 0).any() or (theta > MAX_ANGLE_RAD).any():
            raise ValueError("angles must be in [0, pi/2] radians")
    if isinstance(polarization, str) and polarization not in ("s", "p") and polarization.lower() in ("s", "p"):
        raise ValueError(f"polarization is case-sensitive; use {polarization.lower()!r} instead of {polarization!r}")
    normalize_polarization(polarization)
    check_stack_args(stack.layout.shape[-1], stack.thickness, stack.incoherent, unit_hints=unit_hints)
    for material in stack.materials:
        if isinstance(material, Gridded) and not (material.wavelength.shape == wl.shape and np.allclose(material.wavelength, wl, rtol=1e-5, atol=0)):
            raise ValueError("the stack was tabulated on another wavelength grid; call tabulate(stack, wavelengths) again")
    index = [np.asarray(nk(m, jnp.asarray(wl))) for m in stack.materials]
    layout = np.asarray(stack.layout)
    check_incidence(index[layout[0]], angles, xi)
    if (index[layout[-1]].imag < -GAIN_NOISE).any():
        raise ValueError("gain in the exit medium is not supported; put the gain medium in a layer")
    for message in range_messages(stack, wl):
        warnings.warn(message, MaterialRangeWarning, stacklevel=2)


def check_stack_grid(stack, wavelengths, angles=None, *, xi=None, min_steps=4.0, warn=True):
    """``tmmax.spectra.check_grid`` for a ``Stack``: is the grid fine enough for its coherent fringes?"""
    from .materials import resolve_nk
    from .spectra import check_grid

    index = resolve_nk(stack.materials, stack.layout, jnp.asarray(wavelengths))
    if xi is None:  # normal incidence has the fastest fringes
        xi = 0.0 if angles is None else index[:, 0].real * np.sin(np.min(np.asarray(angles)))
    return check_grid(index, stack.thickness, wavelengths, xi, incoherent=stack.incoherent, min_steps=min_steps, warn=warn)


def checked(fn, *, errors=checkify.user_checks | checkify.float_checks):
    """Wrap ``fn(stack, wavelengths, ...)`` with checks that also run under ``jit`` and ``vmap``.

    The wrapped function returns ``(error, result)``; ``error.get()`` is ``None`` or a message, and
    ``error.throw()`` raises it on the host.
    """

    def body(stack, wavelengths, *args, **kwargs):
        checkify.check(jnp.all(jnp.asarray(stack.thickness) >= 0), "thickness must be >= 0")
        checkify.check(jnp.all(jnp.asarray(wavelengths) > 0), "wavelengths must be > 0")
        out = fn(stack, wavelengths, *args, **kwargs)
        finite = [jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(out)]
        checkify.check(jnp.all(jnp.stack(finite)), "the result is not finite")
        return out

    return checkify.checkify(body, errors=errors)
