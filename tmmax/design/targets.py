"""What a coating should do: targets on wavelengths and angles, compiled into one calculation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..api import spectrum
from ..core.types import Spectrum
from ..optim import smooth_max, smooth_min
from ..stack import Stack, reverse_stack
from ..ultrafast import dispersion_at, wavelength_to_omega

__all__ = [
    "Target",
    "TargetSet",
    "TargetSpec",
    "compile_targets",
    "custom_target",
    "evaluate_targets",
    "spectral_target",
    "target_from_points",
]

_POWERS = ("R", "T", "A", "OD")
_PHASES = {
    "phase_r": ("r", "phase", 1),
    "phase_t": ("t", "phase", 1),
    "gd_r": ("r", "gd", 1),
    "gd_t": ("t", "gd", 1),
    "gdd_r": ("r", "gdd", 2),
    "gdd_t": ("t", "gdd", 2),
    "tod_r": ("r", "tod", 3),
    "tod_t": ("t", "tod", 3),
}
_KINDS = ("eq", "le", "ge", "band")
_REDUCE = ("none", "mean", "max", "min")


class TargetSpec(NamedTuple):
    """One target as written by the user (host side)."""

    quantity: str
    wavelength: np.ndarray
    angle: np.ndarray
    value: np.ndarray  # broadcasts to (n_angles, n_wl); (2, ...) with [low, high] for kind="band"
    tol: np.ndarray
    weight: np.ndarray
    polarization: str
    kind: str
    reduce: str
    side: str
    name: str
    fn: Callable | None = None


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["wl_index", "angle_index", "value", "tol", "weight"],
    meta_fields=["quantity", "polarization", "kind", "reduce", "side", "name", "fn"],
)
@dataclass(frozen=True, eq=False)
class Target:
    """A target with integer positions in the shared grid."""

    wl_index: Array
    angle_index: Array
    value: Array
    tol: Array
    weight: Array
    quantity: str
    polarization: str
    kind: str
    reduce: str
    side: str
    name: str
    fn: Any = None


@partial(jax.tree_util.register_dataclass, data_fields=["wavelengths", "angles", "targets"], meta_fields=[])
@dataclass(frozen=True, eq=False)
class TargetSet:
    """All targets and the grid that holds all of them. Pass it as data to jitted functions."""

    wavelengths: Array  # (n_wl,) metres
    angles: Array  # (n_angles,) radians
    targets: tuple[Target, ...]


def spectral_target(
    quantity: str,
    wavelength,
    value,
    *,
    tol=0.01,
    angle=0.0,
    polarization="u",
    kind="eq",
    weight=1.0,
    reduce="none",
    side="front",
    name=None,
) -> TargetSpec:
    """One target (host side).

    Arguments
    ---------
    quantity:
        ``"R"``, ``"T"``, ``"A"``, ``"OD"`` (optical density), or ``"gd_r"``, ``"gdd_r"``, ``"tod_r"``, ``"phase_r"`` and the same with ``_t`` (fs, fs^2, fs^3, rad).
    wavelength, angle:
        Metres and radians, numbers or arrays; the target holds on their grid.
    value:
        A number, ``(n_wl,)`` or ``(n_angles, n_wl)``; ``(low, high)`` for ``kind="band"``.
    tol:
        The error that counts as 1.
    kind:
        ``"eq"``, ``"le"`` (at most), ``"ge"`` (at least) or ``"band"``.
    reduce:
        ``"none"`` compares point by point; ``"mean"``, ``"max"`` and ``"min"`` first reduce over the wavelengths.
    side:
        ``"back"`` lights the stack from the exit medium.
    """
    if quantity not in _POWERS and quantity not in _PHASES:
        raise ValueError(f"quantity must be one of {[*_POWERS, *_PHASES]}, got {quantity!r}")
    if kind not in _KINDS or reduce not in _REDUCE or side not in ("front", "back"):
        raise ValueError(f"check kind={kind!r} {_KINDS}, reduce={reduce!r} {_REDUCE}, side={side!r} ('front', 'back')")
    if polarization not in ("s", "p", "u"):
        raise ValueError(f"polarization must be 's', 'p' or 'u', got {polarization!r}")
    if quantity in _PHASES and polarization == "u":
        raise ValueError("a phase needs polarization='s' or 'p'")
    wl, th = np.atleast_1d(np.asarray(wavelength, float)), np.atleast_1d(np.asarray(angle, float))
    if (wl <= 0).any() or (wl > 1e-2).any():
        raise ValueError(f"wavelengths must be in metres, got {wl.min():g} to {wl.max():g}")
    if (np.abs(th) >= np.pi / 2).any():
        raise ValueError("angles must be in radians, below pi/2")
    value, tol, weight = (np.asarray(x, float) for x in (value, tol, weight))
    if (tol <= 0).any() or (weight < 0).any():
        raise ValueError("tol must be positive and weight must not be negative")
    if kind == "band":
        if value.shape[:1] != (2,) or (value[0] > value[1]).any():
            raise ValueError("kind='band' needs value=(low, high)")
    return TargetSpec(quantity, wl, th, value, tol, weight, polarization, kind, reduce, side, name or f"{quantity} {kind}")


def target_from_points(quantity: str, points: Sequence[tuple[float, float, float]], *, n: int, **kw) -> TargetSpec:
    """A target along straight lines through ``(wavelength_m, value, tol)`` corners, sampled at ``n`` wavelengths."""
    x, y, tol = np.array(sorted(points), float).T
    wl = np.linspace(x[0], x[-1], n)
    return spectral_target(quantity, wl, np.interp(wl, x, y), tol=np.interp(wl, x, tol), **kw)


def custom_target(
    fn: Callable, value, *, wavelength, angle=0.0, tol=1.0, kind="eq", weight=1.0, polarization="u", side="front", name="custom"
) -> TargetSpec:
    """A target on ``fn(spectrum, wavelengths)`` of any shape, for example a colour. ``fn`` must be a module-level function."""
    base = spectral_target("R", wavelength, value, tol=tol, angle=angle, polarization=polarization, kind=kind, weight=weight, side=side)
    return base._replace(quantity="custom", fn=fn, name=name)


def _union(columns):
    grid = np.unique(np.concatenate(columns))
    keep = np.concatenate([[True], np.diff(grid) > 1e-12 * np.maximum(np.abs(grid[1:]), 1e-300)])
    grid = grid[keep]
    return grid, [np.array([np.argmin(np.abs(grid - v)) for v in c], np.int32) for c in columns]


def compile_targets(specs: Sequence[TargetSpec]) -> TargetSet:
    """Merge the grids of all targets (host side)."""
    if not specs:
        raise ValueError("give at least one target")
    wl, wl_index = _union([s.wavelength for s in specs])
    th, angle_index = _union([s.angle for s in specs])
    put = lambda x: jnp.asarray(x, jnp.result_type(float))  # noqa: E731
    targets = tuple(
        Target(
            jnp.asarray(i),
            jnp.asarray(j),
            put(s.value),
            put(s.tol),
            put(s.weight),
            s.quantity,
            s.polarization,
            s.kind,
            s.reduce,
            s.side,
            s.name,
            s.fn,
        )
        for s, i, j in zip(specs, wl_index, angle_index)
    )
    return TargetSet(put(wl), put(th), targets)


def _view(pair, polarization):
    if polarization == "u":
        return Spectrum(*(0.5 * (getattr(pair.s, n) + getattr(pair.p, n)) for n in ("R", "T", "A")), None, None)
    return getattr(pair, polarization)


def evaluate_targets(stack: Stack, tset: TargetSet) -> tuple[Array, ...]:
    """The value of every target quantity, ``(n_angles, n_wl)`` each, or ``(n_angles,)`` after a reduction. Pure.

    All powers come from one spectrum on the shared grid (one more for ``side="back"``).
    """
    solved = {}
    for side in sorted({t.side for t in tset.targets if t.quantity not in _PHASES}):
        used = {t.polarization for t in tset.targets if t.side == side and t.quantity not in _PHASES}
        pol = used.pop() if len(used) == 1 else "both"
        out = spectrum(reverse_stack(stack) if side == "back" else stack, tset.wavelengths, tset.angles, polarization=pol)
        solved[side] = (lambda p, out=out: _view(out, p)) if pol == "both" else (lambda p, out=out: out)
    values = []
    for t in tset.targets:
        pick = lambda x, t=t: x[t.angle_index][:, t.wl_index]  # noqa: E731
        if t.quantity in _PHASES:
            coefficient, field, order = _PHASES[t.quantity]
            d = dispersion_at(
                stack,
                wavelength_to_omega(tset.wavelengths[t.wl_index]),
                angles=tset.angles[t.angle_index],
                polarization=t.polarization,
                side=t.side,
                quantity=coefficient,
                orders=(order,),
            )
            x = getattr(d, field)
        else:
            seen = solved[t.side](t.polarization)
            if t.quantity == "custom":
                values.append(t.fn(jax.tree_util.tree_map(pick, seen), tset.wavelengths[t.wl_index]))
                continue
            if t.quantity == "OD":
                tiny = jnp.finfo(seen.T.dtype).tiny
                x = -jnp.log10(jnp.maximum(pick(seen.T), tiny))
            else:
                x = pick(getattr(seen, t.quantity))
        if t.reduce == "mean":
            x = jnp.mean(x, -1)
        elif t.reduce != "none":
            sharpness = 20 / jnp.max(t.tol)
            x = (smooth_max if t.reduce == "max" else smooth_min)(x, sharpness, axis=-1)
        values.append(x)
    return tuple(values)
