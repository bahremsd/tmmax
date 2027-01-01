"""Monte Carlo over production errors for any observable."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..api import spectrum
from ..batch import suggest_chunk_size
from ..stack import Stack
from .errors import _static_order, draw_thickness

__all__ = [
    "MCResult",
    "SpectrumObservable",
    "as_callable",
    "check_mc_memory",
    "monte_carlo",
    "monte_carlo_spectrum",
]


class MCResult(NamedTuple):
    """Statistics of an observable; every field has its structure."""

    nominal: Any
    mean: Any
    std: Any  # unbiased
    sem: Any  # standard error of the mean
    mad: Any  # mean |X - nominal|
    quantiles: Any | None  # leaves (n_levels, ...)
    levels: Array | None
    samples: Any | None  # leaves (n_samples, ...)
    thickness: Any | None  # the drawn errors, only with return_samples
    n_samples: Array


def as_callable(observable):
    """A pytree callable: registered classes pass through, plain functions are wrapped (identified by the function object)."""
    return jax.tree_util.Partial(observable) if jax.tree_util.all_leaves([observable]) else observable


def call(observable, d, data):
    """``observable(d)`` or ``observable(d, data)``."""
    return observable(d) if data is None else observable(d, data)


@partial(jax.tree_util.register_dataclass, data_fields=["stack", "wavelengths", "angles"], meta_fields=["polarization"])
@dataclass(frozen=True, eq=False)
class SpectrumObservable:
    """``thickness (N,) -> Spectrum`` of a stack."""

    stack: Stack
    wavelengths: Array
    angles: Array | None = None
    polarization: str = "s"

    def __call__(self, thickness):
        out = spectrum(self.stack.with_thickness(thickness), self.wavelengths, self.angles, polarization=self.polarization)
        drop = lambda s: s._replace(r=None, t=None)  # powers only: complex amplitudes have no quantiles  # noqa: E731
        return type(out)(drop(out.s), drop(out.p)) if self.polarization == "both" else drop(out)


_STATIC = ("n_samples", "batch_size", "levels", "return_samples", "order", "remat")


@partial(jax.jit, static_argnames=_STATIC)
def _run(observable, nominal, model, key, data, ids, offset, *, n_samples, batch_size, levels, return_samples, order, remat):
    tm = jax.tree_util.tree_map

    def draw(i):
        k = jax.random.fold_in(key, i)
        return model.draw(k, nominal) if hasattr(model, "draw") else draw_thickness(model, k, nominal, ids, order)

    evaluate = lambda i: call(observable, draw(i), data)  # noqa: E731
    evaluate = jax.checkpoint(evaluate) if remat else evaluate
    x0 = call(observable, nominal, data)
    index = offset + jnp.arange(n_samples)
    batch = min(batch_size, n_samples)
    if levels is not None or return_samples:
        x = lax.map(evaluate, index, batch_size=batch)
        mean = tm(lambda v: jnp.mean(v, 0), x)
        m2 = tm(lambda v, m: jnp.sum((v - m) ** 2, 0), x, mean)
        mad = tm(lambda v, a: jnp.mean(jnp.abs(v - a), 0), x, x0)
        q = None if levels is None else tm(lambda v: jnp.quantile(v, jnp.asarray(levels, v.dtype), axis=0), x)
    else:

        def add(carry, rows):
            count, mean, m2, dev = carry
            x = jax.vmap(evaluate)(rows)
            n = rows.shape[0]
            total = count + n
            here = tm(lambda v: jnp.mean(v, 0), x)
            m2 = tm(lambda s, v, m, a: s + jnp.sum((v - m) ** 2, 0) + (m - a) ** 2 * (count * n / total), m2, x, here, mean)
            mean = tm(lambda a, m: a + (m - a) * (n / total), mean, here)
            dev = tm(lambda s, v, a: s + jnp.sum(jnp.abs(v - a), 0), dev, x, x0)
            return (total, mean, m2, dev), None

        zero = tm(jnp.zeros_like, x0)
        start = jnp.zeros((), jnp.result_type(float)), zero, zero, zero
        full = n_samples // batch
        carry, _ = lax.scan(add, start, index[: full * batch].reshape(full, batch))
        if n_samples % batch:
            carry, _ = add(carry, index[full * batch :])
        _, mean, m2, dev = carry
        x, q, mad = None, None, tm(lambda s: s / n_samples, dev)
    var = tm(lambda s: s / max(n_samples - 1, 1), m2)
    root = lambda v: jnp.where(v > 0, jnp.sqrt(jnp.where(v > 0, v, 1)), 0)  # finite gradient at 0  # noqa: E731
    std = tm(root, var)
    drawn = jax.vmap(draw)(index) if return_samples else None
    return MCResult(
        x0,
        mean,
        std,
        tm(lambda s: s / np.sqrt(n_samples), std),
        mad,
        q,
        None if levels is None else jnp.asarray(levels),
        x if return_samples else None,
        drawn,
        jnp.asarray(n_samples, jnp.int32),
    )


def monte_carlo(
    observable,
    nominal,
    error_model,
    key,
    *,
    n_samples: int,
    batch_size: int = 256,
    data=None,
    material_ids=None,
    deposition_order="from_exit",
    quantiles: tuple | None = (0.05, 0.5, 0.95),
    return_samples: bool = False,
    sample_offset: int = 0,
    remat: bool = False,
) -> MCResult:
    """Statistics of ``observable(thickness)`` over random production errors.

    Arguments
    ---------
    observable:
        A pure function ``thickness (N,) -> pytree`` (or ``(thickness, data) -> pytree``), or a registered pytree with ``__call__``. Pass
        arrays through ``data`` or the pytree, not through a closure.
    nominal:
        Nominal thicknesses in metres.
    error_model:
        From ``tmmax.manufacturing``, or any pytree with ``draw(key, nominal)``.
    batch_size:
        Samples evaluated at once.
    quantiles:
        Levels to report; they need all samples in memory. ``None`` without ``return_samples`` keeps only running sums.

    The same key gives the same draws for every error size and for two designs, so differences between designs have little noise, and
    gradients at a fixed key are smooth.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    nominal = jax.tree_util.tree_map(jnp.asarray, nominal)
    return _run(
        as_callable(observable),
        nominal,
        error_model,
        key,
        data,
        material_ids,
        sample_offset,
        n_samples=n_samples,
        batch_size=batch_size,
        levels=None if quantiles is None else tuple(quantiles),
        return_samples=return_samples,
        order=_static_order(deposition_order),
        remat=remat,
    )


def monte_carlo_spectrum(stack: Stack, wavelengths, angles, error_model, key, *, n_samples: int, polarization="s", batch_size=None, **kw) -> MCResult:
    """:func:`monte_carlo` of R, T and A of a stack; material numbers come from its layout."""
    wl = jnp.atleast_1d(jnp.asarray(wavelengths))
    angles = None if angles is None else jnp.atleast_1d(jnp.asarray(angles))
    if batch_size is None:
        n_angles = 1 if angles is None else angles.shape[0]
        batch_size = min(1024, suggest_chunk_size(stack.n_layers, n_angles, wl.shape[0], dtype=wl.dtype))
    kw.setdefault("material_ids", stack.layout[1:-1])
    return monte_carlo(
        SpectrumObservable(stack, wl, angles, polarization),
        stack.thickness,
        error_model,
        key,
        n_samples=n_samples,
        batch_size=batch_size,
        **kw,
    )


def check_mc_memory(
    observable,
    nominal,
    *,
    n_samples,
    batch_size=256,
    quantiles=(0.05, 0.5, 0.95),
    return_samples=False,
    data=None,
    limit_bytes=2**30,
) -> int:
    """Bytes of the stored results (host side); warns above ``limit_bytes``."""
    shape = jax.eval_shape(lambda d: call(observable, d, data), nominal)
    one = sum(int(np.prod(x.shape)) * x.dtype.itemsize for x in jax.tree_util.tree_leaves(shape))
    total = one * (n_samples if quantiles is not None or return_samples else batch_size)
    if total > limit_bytes:
        warnings.warn(
            f"{n_samples} samples need {total / 2**30:.1f} GiB; use quantiles=None and return_samples=False",
            UserWarning,
            stacklevel=2,
        )
    return total
