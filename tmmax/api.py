"""The public front door: ``make_stack`` (edge) and the pure ``spectrum``, ``tabulate``, ``thick_substrate``."""

from __future__ import annotations

import dataclasses
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import core
from .core.incoherent import IncoherentIntensities
from .core.types import CoreResult, PolPair, Spectrum
from .materials import constant, is_material, resolve_nk, tabulate_materials
from .stack import Stack
from .validate import GAIN_NOISE, UnknownMaterialError, check_layer_item, check_stack_args, suggest

__all__ = ["PolPair", "Spectrum", "Stack", "make_stack", "solve_stack", "spectrum", "tabulate", "thick_substrate"]


def _load(name, position, database):
    from .io import builtin_names, load_material, open_library, user_data_dir

    try:
        return load_material(name, database=database)
    except LookupError:
        known = set(builtin_names())
        for root in (database, user_data_dir()):
            if root is not None:
                root = getattr(root, "path", root)
                try:
                    known |= set(open_library(root).names)
                except FileNotFoundError:
                    pass
        hint = suggest(name, sorted(known)) or (
            f"tmmax.io.list_materials() lists the names, tmmax.io.search({name!r}) looks in their descriptions, and a number such as 1.52 is a constant index."
        )
        raise UnknownMaterialError(f"Unknown material {name!r} in layers[{position}]. {hint}") from None


def make_stack(layers, thickness, *, incoherent=None, database=None, n_mat_max: int | None = None, unit_hints: bool = True) -> Stack:
    """Build and validate a :class:`Stack`. This is the only place where names become data.

    Arguments
    ---------
    layers:
        ``N + 2`` items, incidence medium first: a material name (``"SiO2"``, or
        ``"ref.info-[shelf, book, page]"``), a number (``n`` or ``n + i k`` with ``k > 0`` for loss) or a
        ``Material`` object.
    thickness:
        ``N`` thicknesses in metres; 0 is allowed.
    incoherent:
        One bool per layer, ``True`` for a thick layer where only intensities add. ``None`` means all coherent. This is a picture of rays: keep metals
        and layers beyond total reflection coherent, or ``R`` can come out above 1.
    database:
        Folder (or ``MaterialLibrary``) searched after the built-in materials.
    n_mat_max:
        Pad the material tuple to this length, so materials can be added later without a new shape.
    unit_hints:
        ``False`` accepts thicknesses above 0.1 m.

    Equal names and equal numbers share one entry of ``Stack.materials``; the same ``Material`` object used
    twice does too.
    """
    layers = list(layers)
    flags = None if incoherent is None else [bool(x) for x in np.asarray(incoherent).reshape(-1)]
    for i, item in enumerate(layers):
        check_layer_item(item, i)
    thickness = jnp.asarray(thickness)
    if not jnp.issubdtype(thickness.dtype, jnp.floating):
        thickness = thickness.astype(jnp.result_type(float))
    check_stack_args(len(layers), thickness, flags, unit_hints=unit_hints)

    index: dict[tuple, int] = {}
    materials: list = []
    layout: list[int] = []
    for i, item in enumerate(layers):
        if isinstance(item, str):
            key: tuple = ("name", item)
        elif is_material(item):
            key = ("object", id(item))
        else:
            key = ("number", complex(item))
        if key not in index:
            index[key] = len(materials)
            if key[0] == "name":
                item = _load(item, i, database)
            elif key[0] == "number":
                item = constant(key[1])
            materials.append(item)
        layout.append(index[key])
    for position, medium in ((0, "incidence"), (len(layers) - 1, "exit")):
        k = getattr(materials[layout[position]], "k", None)
        if k is not None and np.min(np.asarray(k)) < -GAIN_NOISE:
            raise ValueError(f"gain in the {medium} medium is not supported; put the gain medium in a layer")
    if n_mat_max is not None:
        if n_mat_max < len(materials):
            raise ValueError(f"n_mat_max={n_mat_max} is smaller than the {len(materials)} materials of this stack")
        materials += [constant(1.0)] * (n_mat_max - len(materials))
    return Stack(
        tuple(materials),
        jnp.asarray(layout, jnp.int32),
        thickness,
        tuple(flags) if flags and any(flags) else (),
    )


def _incidence(nk0: Array, angles, xi):
    """``(xi, q0)`` on the grid ``(n_angles, n_wl)`` from angles in radians or from ``xi``."""
    if angles is not None and xi is not None:
        raise ValueError("give angles or xi, not both")
    if xi is not None:
        xi = jnp.atleast_1d(jnp.asarray(xi))
        if xi.ndim == 1:
            xi = jnp.broadcast_to(xi[:, None], (xi.shape[0], nk0.shape[0]))
        return xi, None
    theta = jnp.zeros(1, nk0.real.dtype) if angles is None else jnp.atleast_1d(jnp.asarray(angles))
    return jnp.sin(theta)[:, None] * nk0, jnp.cos(theta)[:, None] * nk0


def solve_stack(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    paired=False,
    polarization="s",
    outputs=frozenset({"rt"}),
    chunk_size=None,
    interface_fn=None,
    interface_params=None,
    remat=False,
    n_orders=None,
    combine="scan",
) -> tuple[CoreResult | PolPair, Array, Array]:
    """Shared entry of the feature packages: ``(core result, nk (n_wl, N+2), xi)``. Pure.

    ``outputs`` are the core names for a coherent stack, and ``"back"``, ``"intensities"``, ``"groups"`` for a
    stack with incoherent layers.
    """
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    nk = resolve_nk(stack.materials, stack.layout, wl)
    if paired:
        if angles is not None and xi is not None:
            raise ValueError("give angles or xi, not both")
        theta = jnp.zeros_like(wl) if angles is None else jnp.atleast_1d(jnp.asarray(angles))
        chosen = theta if xi is None else jnp.atleast_1d(jnp.asarray(xi))
        if chosen.shape != wl.shape:
            raise ValueError(f"paired=True needs one angle per wavelength; got {chosen.shape} and {wl.shape}")
        x, q0 = (jnp.sin(theta) * nk[:, 0], jnp.cos(theta) * nk[:, 0]) if xi is None else (chosen, None)
    else:
        x, q0 = _incidence(nk[:, 0], angles, xi)
    fn = core.fresnel_coefficients if interface_fn is None else interface_fn
    common = {
        "q0": q0,
        "chunk_size": chunk_size,
        "paired": paired,
        "polarization": polarization,
        "outputs": outputs,
        "interface_fn": fn,
        "interface_params": interface_params,
        "remat": remat,
        "combine": combine,
    }
    if any(stack.incoherent):
        out = core.incoherent(nk, stack.thickness, wl, x, incoherent=stack.incoherent, n_orders=n_orders, **common)
    elif n_orders is not None:
        raise ValueError("n_orders needs a stack with exactly one incoherent layer")
    else:
        out = core.coherent(nk, stack.thickness, wl, x, **common)
    return out, nk, x


def _wrap(res) -> Spectrum | PolPair:
    if isinstance(res, PolPair):
        return PolPair(_wrap(res.s), _wrap(res.p))
    return Spectrum(res.R, res.T, 1 - res.R - res.T, res.r, res.t)


@partial(jax.jit, static_argnames=("polarization", "chunk_size", "interface_fn", "paired", "combine"))
def spectrum(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    polarization="s",
    chunk_size=None,
    interface_fn=None,
    interface_params=None,
    paired=False,
    combine="scan",
) -> Spectrum | PolPair:
    """Reflectance, transmittance and absorptance of a stack. Pure: ``jit``, ``vmap`` and ``grad`` work.

    Arguments
    ---------
    stack:
        From :func:`make_stack` or :func:`tabulate`.
    wavelengths:
        ``(n_wl,)`` vacuum wavelengths in metres.
    angles:
        ``(n_angles,)`` angles of incidence in radians; ``None`` means normal incidence.
    xi:
        Instead of ``angles``: in-plane wavevectors ``n0 sin(theta0)``, ``(n_xi,)`` or ``(n_xi, n_wl)``, complex allowed.
    polarization:
        ``"s"``, ``"p"``, ``"both"`` (returns ``PolPair(s, p)``) or ``"u"`` (powers averaged, ``r = t = None``).
    chunk_size:
        Evaluate at most this many grid points at once to bound the memory.
    interface_fn, interface_params:
        Interface plug-in (``tmmax.core.interfaces``); ``None`` keeps Fresnel.
    paired:
        ``True`` takes ``(wavelength_i, angle_i)`` pairs instead of the grid; the result is ``(n_points,)``.
    combine:
        ``"scan"`` joins one layer after the other. ``"associative"`` joins neighbours in pairs: the same numbers up to rounding, much faster on
        a GPU for hundreds of layers and more, slower on a CPU.

    Returns
    -------
    Spectrum
        ``(R, T, A, r, t)`` with arrays of shape ``(n_angles, n_wl)``. ``A = 1 - R - T`` is the absorption of the
        film only for a lossless incidence medium. Stacks with incoherent layers have ``r = t = None``. Values are
        not checked here; call ``tmmax.validate.check_inputs`` once.
    """
    res, _, _ = solve_stack(
        stack,
        wavelengths,
        angles,
        xi=xi,
        paired=paired,
        polarization=polarization,
        chunk_size=chunk_size,
        interface_fn=interface_fn,
        interface_params=interface_params,
        combine=combine,
    )
    return _wrap(res)


def tabulate(stack: Stack, wavelengths) -> Stack:
    """Evaluate every material once on ``wavelengths`` and return a ``Stack`` that only holds tables.

    Use it before a loop over thicknesses or layouts on a fixed grid. Call ``spectrum`` with the same grid.
    """
    return dataclasses.replace(stack, materials=tabulate_materials(stack.materials, wavelengths))


@partial(jax.jit, static_argnames=("polarization", "n_orders", "return_factors", "chunk_size"))
def thick_substrate(
    stack: Stack,
    wavelengths,
    angles=None,
    *,
    xi=None,
    polarization="s",
    n_orders=None,
    return_factors=False,
    chunk_size=None,
) -> Spectrum | PolPair | tuple[Spectrum, IncoherentIntensities]:
    """Coated thick substrate: exactly one incoherent layer with a front and a back coating.

    ``n_orders`` keeps the first ``n_orders`` round trips in the substrate (a wedged sample or a small detector
    aperture); it is a detector model, so ``R + T + A = 1`` then no longer describes absorption. ``None`` sums all
    orders. ``return_factors=True`` (for ``"s"`` or ``"p"``) also returns the powers inside the substrate.
    """
    if sum(stack.incoherent) != 1:
        raise ValueError(f"thick_substrate needs exactly one incoherent layer, got {sum(stack.incoherent)}; spectrum() handles any other pattern")
    res, _, _ = solve_stack(
        stack,
        wavelengths,
        angles,
        xi=xi,
        polarization=polarization,
        n_orders=n_orders,
        chunk_size=chunk_size,
        outputs=frozenset({"intensities"}) if return_factors else frozenset({"rt"}),
    )
    if not return_factors:
        return _wrap(res)
    if not isinstance(res, CoreResult) or res.info is None:
        raise ValueError("return_factors needs polarization='s' or 'p'")
    return _wrap(res), res.info  # type: ignore[return-value]
