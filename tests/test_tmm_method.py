"""``tmm(..., method="stable")`` (CORE-10) and the static coherency plan of the 1.x path (INC-01)."""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest
import tmm as byrnes

from tmmax.data import create_data
from tmmax.incoherent import coherency_structure
from tmmax.tmm import find_coh_and_incoh_indices, tmm

WL = np.linspace(450e-9, 800e-9, 5)
TH = np.array([0.0, 0.7, 1.3])
MIRROR = ["Air", *["TiO2", "SiO2"] * 4, "SiO2"], [60e-9, 95e-9] * 4


def test_default_is_the_transfer_matrix():
    a, b = tmm(*MIRROR, WL, TH), tmm(*MIRROR, WL, TH, method="transfer")
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("pol", ["s", "p"])
def test_both_methods_agree(precision, pol):
    old, new = tmm(*MIRROR, WL, TH, polarization=pol), tmm(*MIRROR, WL, TH, polarization=pol, method="stable")
    assert type(new) is tuple and new[0].shape == (3, 5) and new[0].dtype == old[0].dtype
    for a, b in zip(old, new):
        np.testing.assert_allclose(a, b, atol=precision.tol(1e-5, 1e-11))


def index(name, wl):
    table = np.asarray(create_data([name])[0], float)
    return np.interp(wl, table[0], table[1]) + 1j * np.interp(wl, table[0], table[2])


def test_thick_germanium(precision):
    wl = 600e-9
    R, T = tmm(["Air", "Ge", "Air"], [50e-6], [wl], [0.0], method="stable", out_of_range="clamp")
    ref = byrnes.coh_tmm("s", [index("Air", wl), index("Ge", wl), index("Air", wl)], [np.inf, 50e-6, np.inf], 0, wl)
    assert float(R[0, 0]) == pytest.approx(ref["R"], abs=precision.tol(1e-5, 1e-9)) and float(T[0, 0]) < 1e-20


@pytest.mark.parametrize("flags", [[0, 1], [1, 0], [1, 1], [0, 0]])
def test_incoherent_layers(precision, flags):
    names, d = ["Air", "TiO2", "SiO2", "Air"], [80e-9, 5e-6]
    out = tmm(names, d, WL, TH, incoherent=[bool(f) for f in flags], method="stable", polarization="p")
    c = ["i", *("i" if f else "c" for f in flags), "i"]
    for i, j in itertools.product(range(3), range(5)):
        n = [index(m, WL[j]) for m in names]
        ref = byrnes.inc_tmm("p", n, [np.inf, *d, np.inf], c, TH[i], WL[j])
        assert float(out[0][i, j]) == pytest.approx(ref["R"], abs=precision.tol(2e-5, 1e-9))
        assert float(out[1][i, j]) == pytest.approx(ref["T"], abs=precision.tol(2e-5, 1e-9))


def test_arguments():
    with pytest.raises(ValueError, match="'transfer' or 'stable'"):
        tmm(*MIRROR, WL, TH, method="fast")
    with pytest.raises(TypeError):
        tmm(*MIRROR, WL, TH, None, "s", None, None, "stable")
    with pytest.raises(ValueError):
        tmm(MIRROR[0], [-1e-9] * 8, WL, TH, method="stable")
    masked = tmm(["Air", "Si", "Air"], [1e-7], [500e-9, 3e-6], [0.0], method="stable", out_of_range="nan")
    assert np.isnan(masked[0][0, 0]) and np.isfinite(masked[0][0, 1])


def indices_1_1_5(coherency_list):
    """The JAX implementation of tmmax 1.1.5, copied as a reference."""
    padded = jnp.pad(coherency_list, pad_width=(1, 1), constant_values=1)
    changes = jnp.diff(padded, prepend=1 - padded[0])
    start, end = jnp.where(changes == -1)[0], jnp.delete(jnp.where(changes == 1)[0] - 1, 0)
    groups, indices = jnp.stack([start, end], axis=1), jnp.where(padded == 1)[0]
    order = indices
    for i, group in enumerate(groups):
        at = jnp.searchsorted(order, group[0])
        order = jnp.delete(jnp.insert(order, at, -i - 1), at - 1)
    return groups, indices, order


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_plan_equals_the_old_indices(size):
    patterns = list(itertools.product((0, 1), repeat=size))
    for flags in patterns[:: max(1, len(patterns) // 8)] + patterns[-1:]:
        flags = jnp.array(flags)
        for new, old in zip(find_coh_and_incoh_indices(flags), indices_1_1_5(flags), strict=True):
            np.testing.assert_array_equal(new, old)
            assert new.shape == old.shape and new.dtype == old.dtype


def test_plan_is_hashable():
    assert hash(coherency_structure([0, 1])) == hash(coherency_structure(np.array([False, True])))
