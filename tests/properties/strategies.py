"""Hypothesis strategies and fixed-shape stack helpers for the property tests.

Every drawn value is ``float32``-exact (``width=32``) in both the float32 and the
x64 job, as guide 5.2 requires.  Under ``JAX_ENABLE_X64=1`` the drawn arrays are
cast to ``float64`` right before the kernel call (``WORK_DTYPE``); no value is
drawn at width 64.

Fixed shapes (guide step 2): four materials ``(n_mat=4)`` with ``data`` shape
``(4, 3, 2)``, three wavelengths, three angles.  ``N`` (the number of finite
layers) is never drawn: tests parametrize it over ``[1, 2, 5]`` so the jitted
kernel compiles once per shape.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

# Output dtype of the kernel for the values we feed it: float64 under x64.
WORK_DTYPE = np.float64 if jax.config.jax_enable_x64 else np.float32

# Material indices: 0 = ambient, 1 = exit, 2 = A, 3 = B.
N_MAT = 4
N_WL = 3
N_ANG = 3

#: Synthetic nk table wavelength nodes (metres).  The query wavelengths sit
#: strictly inside this interval, so ``jnp.interp`` is exact for constant n/k.
TABLE_WL = np.array([1e-9, 1e-3], dtype=np.float32)

# SOFT-04 ranges.  Hypothesis requires width=32 bounds to be exactly
# representable as float32, so each bound is the float32 value itself.
D_MIN = float(np.float32(5e-9))
D_MAX = float(np.float32(8e-7))
F_MIN = float(np.float32(0.05))
F_MAX = float(np.float32(0.95))
WL_MIN = float(np.float32(4e-7))
WL_MAX = float(np.float32(7e-7))
TH_MAX = float(np.float32(1.2))
N_MAX = 4.0
K_MAX = 0.5


class Stack(NamedTuple):
    """A fixed drawing: ``n``/``k`` per material, ``idx`` (N+2,), ``d`` (N,) metres."""

    n: np.ndarray
    k: np.ndarray
    idx: np.ndarray
    d: np.ndarray


def to_work(value):
    """Cast a drawn (float32-exact / int) array to the kernel working dtype."""
    return np.asarray(value, dtype=WORK_DTYPE)


def make_data(n, k):
    """Build the ``(4, 3, 2)`` synthetic nk table (constant n, k) in the working dtype."""
    n = np.asarray(n, dtype=WORK_DTYPE)
    k = np.asarray(k, dtype=WORK_DTYPE)
    data = np.zeros((N_MAT, 3, 2), dtype=WORK_DTYPE)
    data[:, 0, :] = TABLE_WL.astype(WORK_DTYPE)
    data[:, 1, :] = n[:, None]
    data[:, 2, :] = k[:, None]
    return data


@st.composite
def stacks(draw, n_layers, lossless):
    """Draw a physical stack inside the SOFT-04 ranges.

    Ambient is air (``n=1, k=0``) and the exit medium is lossless (``k=0``), so
    the legacy coherent kernel never sees total internal reflection (FIX-02
    regime).  ``idx`` is ``[0, A|B ..., 1]`` with ``n_layers`` interior layers.
    """
    n = draw(hnp.arrays(np.float32, N_MAT, elements=st.floats(1.0, N_MAX, width=32)))
    if lossless:
        k = np.zeros(N_MAT, dtype=np.float32)
    else:
        k = draw(hnp.arrays(np.float32, N_MAT, elements=st.floats(0.0, K_MAX, width=32)))
    n = np.array(n, dtype=np.float32, copy=True)
    k = np.array(k, dtype=np.float32, copy=True)
    n[0] = np.float32(1.0)
    k[0] = np.float32(0.0)
    k[1] = np.float32(0.0)
    idx = np.r_[
        0,
        draw(st.lists(st.integers(2, 3), min_size=n_layers, max_size=n_layers)),
        1,
    ].astype(np.int32)
    d = draw(hnp.arrays(np.float32, n_layers, elements=st.floats(D_MIN, D_MAX, width=32)))
    return Stack(n, k, idx, np.array(d, dtype=np.float32, copy=True))


@st.composite
def wavelengths(draw):
    """Draw three query wavelengths (metres) strictly inside the synthetic table."""
    return draw(hnp.arrays(np.float32, N_WL, elements=st.floats(WL_MIN, WL_MAX, width=32)))


@st.composite
def angles(draw):
    """Draw three incidence angles (radians) in the SOFT-04 range."""
    return draw(hnp.arrays(np.float32, N_ANG, elements=st.floats(0.0, TH_MAX, width=32)))


def rt(stack, wl, th, polarization):
    """Thin wrapper over the legacy jitted coherent kernel."""
    from tmmax.tmm import vectorized_coh_tmm

    return vectorized_coh_tmm(
        make_data(stack.n, stack.k),
        np.asarray(stack.idx, dtype=np.int32),
        to_work(stack.d),
        to_work(wl),
        to_work(th),
        polarization,
    )


def make_polarization(is_p):
    """``jnp.array([False])`` for s, ``jnp.array([True])`` for p."""
    import jax.numpy as jnp

    return jnp.asarray([bool(is_p)])


def split_layer(stack, layer, fraction):
    """Split finite layer ``layer`` (0-based) into two equal-material layers.

    The split thicknesses ``d1`` and ``d2`` are ``float32``-exact values derived
    from the drawn unsplit thickness and the fraction; the unsplit stack uses
    their sum in the working dtype.  ``d1`` and ``d2`` are returned as the raw
    (float32) numbers so the test can prove the sum exactly.
    """
    d0 = np.float64(stack.d[layer])
    f = np.float64(fraction)
    d1 = np.float32(f * d0)
    d2 = np.float32(d0 - np.float64(d1))
    d1w = to_work(d1)
    d2w = to_work(d2)
    d_unsplit = d1w + d2w

    base_d = to_work(stack.d).copy()
    base_d[layer] = d_unsplit
    base = Stack(stack.n, stack.k, stack.idx, base_d)

    split_d = [to_work(x) for x in stack.d]
    split_d[layer : layer + 1] = [d1w, d2w]
    split_idx = [int(x) for x in stack.idx]
    split_idx.insert(layer + 2, int(stack.idx[layer + 1]))
    split = Stack(
        stack.n,
        stack.k,
        np.asarray(split_idx, dtype=np.int32),
        np.asarray(split_d, dtype=WORK_DTYPE),
    )
    return base, split, d1, d2, d_unsplit


def insert_medium(stack, thickness, at_ambient):
    """Add one layer of the incidence (``at_ambient=True``) or exit medium."""
    material = 0 if at_ambient else 1
    if at_ambient:
        idx = np.r_[material, stack.idx].astype(np.int32)
        d = np.r_[to_work(thickness), to_work(stack.d)]
    else:
        idx = np.r_[stack.idx, material].astype(np.int32)
        d = np.r_[to_work(stack.d), to_work(thickness)]
    return Stack(stack.n, stack.k, idx, d)


def reverse_stack(stack):
    """Reverse the layer order (the old exit medium becomes the incidence medium)."""
    return Stack(stack.n, stack.k, stack.idx[::-1].copy(), stack.d[::-1].copy())


def exit_angle(theta, n_exit):
    """Snell angle in the reversed incidence medium: ``sin(t') = sin(t)/n_exit``."""
    return np.arcsin(np.sin(to_work(theta)) / to_work(n_exit)).astype(WORK_DTYPE)
