"""Interface fields, layer peaks and the laser-coating objective (FLD-07)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm
from core._stacks import WL, byrnes, random_stack

import tmmax
from tmmax.fields import (
    absolute_field,
    field_profile,
    high_index_peak_fraction,
    interface_field_intensity,
    layer_peak_intensity,
    lidt_term,
    smooth_max,
)


def _stack(nk, d):
    return tmmax.make_stack([complex(n) for n in nk], d)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_interfaces_vs_byrnes(precision, pol):
    nk, d = random_stack(np.random.default_rng(0), 4)
    out = interface_field_intensity(_stack(nk, d), [WL], [0.7], polarization=pol)
    ref = byrnes(nk, d, nk[0].real * np.sin(0.7), WL, pol)

    def I(layer, z):
        p = tmm.position_resolved(layer, z, ref)
        return sum(abs(p[k]) ** 2 for k in ("Ex", "Ey", "Ez"))

    np.testing.assert_allclose(out.after[0, 0, :4], [I(j + 1, 0) for j in range(4)], atol=precision.tol(2e-5, 1e-12))
    np.testing.assert_allclose(out.before[0, 0, 1:], [I(j + 1, d[j]) for j in range(4)], atol=precision.tol(2e-5, 1e-12))
    if pol == "s":
        np.testing.assert_allclose(out.before, out.after, atol=precision.tol(1e-5, 1e-12))
    np.testing.assert_allclose(out.z, np.concatenate([[0], np.cumsum(d)]), rtol=1e-6)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("lossy", [False, True])
def test_peaks_vs_dense_sampling(precision, pol, lossy):
    nk, d = random_stack(np.random.default_rng(3), 5, lossy=lossy)
    s = _stack(nk, d)
    out = layer_peak_intensity(s, [WL], [0.6], polarization=pol)
    dense = field_profile(s, [WL], [0.6], polarization=pol, points_per_layer=4001, outputs=("intensity",))
    best = np.asarray(dense.intensity[0, 0]).reshape(5, -1).max(1)
    np.testing.assert_allclose(out.peak[0, 0], best, rtol=precision.tol(2e-5, 1e-6))
    assert ((out.z_peak >= 0) & (out.z_peak[0, 0] <= s.thickness * (1 + 1e-6))).all()


def test_quarter_wave_mirror(x64):
    pairs, nh, nl = 10, 2.35, 1.46
    nk = [1.0] + [nh, nl] * pairs + [nh, 1.52]
    d = [WL / 4 / n for n in nk[1:-1]]
    s = _stack(nk, d)
    surface = interface_field_intensity(s, [WL]).before[0, 0, 0]
    assert surface < 1e-3  # node at the surface of an H-terminated mirror
    peak = np.asarray(layer_peak_intensity(s, [WL]).peak[0, 0])
    assert peak[2] / peak[0] == pytest.approx((nl / nh) ** 2, rel=0.03)
    high = np.arange(len(d)) % 2 == 0
    assert high_index_peak_fraction(peak, high) == pytest.approx(1.0)


def test_small_helpers():
    assert high_index_peak_fraction([0.4, 1.0, 0.5], [True, False, True]) == pytest.approx(0.5)
    assert high_index_peak_fraction(np.ones((2, 3)), np.zeros(3, bool)).tolist() == [0, 0]
    x = jnp.array([0.3, 1.0, 0.9])
    assert 1.0 <= smooth_max(x, temperature=0.05) <= 1.0 + 0.05 * np.log(3)
    assert absolute_field(1.0, 1.0) == pytest.approx(27.45, rel=1e-3)
    with pytest.raises(ValueError, match="'u'"):
        layer_peak_intensity(_stack([1, 2, 1], [1e-7]), [WL], polarization="u")


def test_objective_term(x64):
    s = _stack([1, 2.3, 1.46, 2.3, 1.5], [7e-8, 1.1e-7, 6e-8])
    fn, data = lidt_term(s, [WL, 1.02 * WL], polarization="both", layers=[True, False, True])
    d = s.thickness
    g = jax.grad(fn)(d, data)
    for i in range(3):
        fd = (fn(d.at[i].add(1e-13), data) - fn(d.at[i].add(-1e-13), data)) / 2e-13
        assert g[i] == pytest.approx(fd, rel=1e-4)
    assert fn(d - 1e-19 * g / jnp.linalg.norm(g) * 1e10, data) < fn(d, data)
