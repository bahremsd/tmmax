"""One number for a design. A residual of 1 means "one tolerance off"."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..materials import resolve_nk
from ..stack import Stack
from .targets import TargetSet, evaluate_targets

__all__ = ["Penalty", "merit", "merit_loss", "merit_per_target", "residual_vector", "target_residuals"]


class Penalty(NamedTuple):
    """An extra cost: ``"total_thickness"`` or ``"optical_thickness"`` above ``value`` (metres), or layers thinner than ``value`` (``"min_layer"``)."""

    kind: str
    weight: float
    value: float


def _hinge(x, smooth):
    return jnp.maximum(x, 0) if smooth is None else jax.nn.softplus(smooth * x) / smooth


def target_residuals(stack: Stack, tset: TargetSet, *, smooth_hinge=None) -> tuple[tuple[Array, Array], ...]:
    """``(residual, weight)`` of every target in units of its tolerance. Pure."""
    out = []
    for t, x in zip(tset.targets, evaluate_targets(stack, tset)):
        if t.kind == "eq":
            r = (x - t.value) / t.tol
        elif t.kind == "le":
            r = _hinge((x - t.value) / t.tol, smooth_hinge)
        elif t.kind == "ge":
            r = _hinge((t.value - x) / t.tol, smooth_hinge)
        else:
            r = _hinge((t.value[0] - x) / t.tol, smooth_hinge) + _hinge((x - t.value[1]) / t.tol, smooth_hinge)
        out.append((r, jnp.broadcast_to(t.weight, r.shape)))
    return tuple(out)


def residual_vector(stack: Stack, tset: TargetSet) -> Array:
    """Weighted residuals ``(K,)`` whose sum of squares is ``merit(form="rms")**2``. Pure; for least-squares solvers."""
    parts = target_residuals(stack, tset)
    total = sum(jnp.sum(w) for _, w in parts)
    return jnp.concatenate([jnp.ravel(r * jnp.sqrt(w / total)) for r, w in parts])


def _penalty(stack, tset, penalties):
    total, d = 0.0, stack.thickness
    for p in penalties:
        if p.kind == "total_thickness":
            total = total + p.weight * _hinge(jnp.sum(d) / p.value - 1, None) ** 2
        elif p.kind == "optical_thickness":
            middle = tset.wavelengths[tset.wavelengths.shape[0] // 2]
            n = jnp.real(resolve_nk(stack.materials, stack.layout, middle[None])[0, 1:-1])
            total = total + p.weight * _hinge(jnp.sum(n * d) / p.value - 1, None) ** 2
        elif p.kind == "min_layer":  # a bump between 0 and value: a layer goes away or becomes thick enough
            x = jnp.clip(d / p.value, 0, 1)
            total = total + p.weight * jnp.sum(16 * (x * (1 - x)) ** 2)
        else:
            raise ValueError(f"unknown penalty {p.kind!r}; use 'total_thickness', 'optical_thickness' or 'min_layer'")
    return total


def merit_loss(stack: Stack, tset: TargetSet, *, form="rms", p=2.0, beta=50.0, smooth_hinge=None, penalties=()) -> Array:
    """What optimisers minimise: the square of the ``"rms"`` merit (smooth at zero), or the merit itself for the other forms. Pure."""
    parts = target_residuals(stack, tset, smooth_hinge=smooth_hinge)
    r = jnp.concatenate([jnp.ravel(x) for x, _ in parts])
    w = jnp.concatenate([jnp.ravel(x) for _, x in parts])
    w = w / jnp.sum(w)
    if form == "rms":
        value = jnp.sum(w * r * r)
    elif form == "power":
        size = jnp.abs(r)
        s = jnp.sum(w * jnp.where(size > 0, jnp.where(size > 0, size, 1) ** p, 0))
        value = jnp.where(s > 0, jnp.where(s > 0, s, 1) ** (1 / p), 0)
    elif form == "minimax":
        value = jax.scipy.special.logsumexp(beta * jnp.abs(r), b=w) / beta
    else:
        raise ValueError(f"form must be 'rms', 'power' or 'minimax', got {form!r}")
    return value + _penalty(stack, tset, penalties)


@partial(jax.jit, static_argnames=("form", "penalties"))
def merit(stack: Stack, tset: TargetSet, *, form="rms", p=2.0, beta=50.0, smooth_hinge=None, penalties=()) -> Array:
    """Merit of a design; 0 means that every target is met. Pure.

    ``"rms"`` is the usual root mean square, ``"power"`` the ``p``-norm mean, ``"minimax"`` a smooth maximum with sharpness ``beta``.
    ``penalties`` is a tuple of :class:`Penalty`.
    """
    value = merit_loss(stack, tset, form=form, p=p, beta=beta, smooth_hinge=smooth_hinge, penalties=penalties)
    if form != "rms":
        return value
    return jnp.where(value > 0, jnp.sqrt(jnp.where(value > 0, value, 1)), 0)


def merit_per_target(stack: Stack, tset: TargetSet) -> tuple[Array, ...]:
    """The rms merit of every target alone. Pure."""
    return tuple(jnp.sqrt(jnp.sum(w * r * r) / jnp.maximum(jnp.sum(w), 1e-30)) for r, w in target_residuals(stack, tset))
