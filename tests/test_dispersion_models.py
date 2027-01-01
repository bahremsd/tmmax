"""Dispersion model families (MAT-06)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from oracle import dispersion as ref

from tmmax import units
from tmmax.materials import Cauchy, DrudeLorentz, Sellmeier, TaucLorentz, nk
from tmmax.materials.dispersion import eps_drude_lorentz, eps_tauc_lorentz
from tmmax.materials.presets import bk7_schott, fused_silica_malitson1965

WL = np.linspace(250e-9, 2000e-9, 60)
TL = (1.1, 1.5, 122.0, 3.45, 2.54)  # eps_inf, eg, a, e0, c: typical amorphous silicon numbers
CASES = [
    (
        Cauchy(a=1.45, b_um2=0.004, c_um4=1e-4, k_amp=0.01, k_decay_per_eV=1.5, k_edge_eV=4.0),
        lambda wl: ref.cauchy(wl, 1.45, 0.004, 1e-4, 0.01, 1.5, 4.0),
    ),
    (Sellmeier(b=[0.7, 0.4, 0.9], c_um2=[0.005, 0.014, 98.0]), lambda wl: ref.sellmeier(wl, [0.7, 0.4, 0.9], [0.005, 0.014, 98.0])),
    (
        DrudeLorentz(eps_inf=4.0, plasma_eV=9.0, gamma_drude_eV=0.05, amp_eV2=[2.0, 5.0], e0_eV=[3.0, 4.5], gamma_eV=[0.5, 1.0]),
        lambda wl: ref.drude_lorentz(wl, 4.0, 9.0, 0.05, [2.0, 5.0], [3.0, 4.5], [0.5, 1.0]),
    ),
    (DrudeLorentz(eps_inf=3.9, plasma_eV=1.8, gamma_drude_eV=0.1), lambda wl: ref.drude_lorentz(wl, 3.9, 1.8, 0.1, [], [], [])),
]
MODELS = [m for m, _ in CASES] + [TaucLorentz(eps_inf=1.1, eg_eV=1.5, a_eV=[122.0, 20.0], e0_eV=[3.45, 5.0], c_eV=[2.54, 1.0])]


@pytest.mark.parametrize("model, oracle", CASES, ids=[type(m).__name__ for m, _ in CASES])
def test_against_the_numpy_oracle(precision, model, oracle):
    model = jax.tree_util.tree_map(lambda x: jnp.asarray(x, precision.real), model)
    out = nk(model, jnp.asarray(WL, precision.real))
    assert out.dtype == precision.complex
    np.testing.assert_allclose(out, oracle(WL), rtol=precision.tol(3e-5, 1e-12), atol=1e-7 if not precision.x64 else 0)


def test_fused_silica_and_bk7_catalogue_values(x64):
    d_line = jnp.asarray(0.5875618e-6)
    assert complex(nk(fused_silica_malitson1965(), d_line)) == pytest.approx(1.45846, abs=1e-5)
    assert complex(nk(bk7_schott(), d_line)) == pytest.approx(1.51680, abs=1e-5)


def test_tauc_lorentz_real_part_is_the_kramers_kronig_transform(x64):
    eps_inf, eg, a, e0, c = TL
    eps2 = lambda E: ref.tauc_lorentz_eps2(E, eg, a, e0, c)  # noqa: E731
    for E in (0.8, 2.0, 3.0, 5.0):
        out = complex(eps_tauc_lorentz(E, eps_inf, eg, [a], [e0], [c]))
        assert out.imag == pytest.approx(float(eps2(np.array([E]))[0]), rel=1e-12)
        assert out.real == pytest.approx(ref.kramers_kronig_eps1(eps2, E, eg, eps_inf), abs=1e-5)


def test_tauc_lorentz_limits_and_gap(x64):
    f = lambda E: eps_tauc_lorentz(E, *TL[:2], *([x] for x in TL[2:]))  # noqa: E731
    assert float(f(1.2).imag) == 0 and complex(f(1e4)) == pytest.approx(TL[0], abs=1e-3)
    at_gap = jax.value_and_grad(lambda eg: f(jnp.asarray(1.5)).real + eps_tauc_lorentz(1.5, 1.1, eg, [122.0], [3.45], [2.54]).real)(1.5)
    assert np.isfinite(at_gap).all()
    assert abs(f(1.5) - f(1.5 + 1e-7)) < 1e-4


def test_drude_lorentz_limits(x64):
    assert complex(eps_drude_lorentz(1e-9, 2.0, 0.0, 1.0, [3.0], [2.0], [0.1])) == pytest.approx(2 + 3 / 4, rel=1e-6)
    assert complex(eps_drude_lorentz(1e3, 2.0, 5.0, 0.1, [], [], [])) == pytest.approx(2.0, abs=1e-4)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_passive_smooth_and_differentiable(x64, model):
    wl = jnp.asarray(WL)
    assert (nk(model, wl).imag >= 0).all()
    leaves, treedef = jax.tree_util.tree_flatten(jax.tree_util.tree_map(lambda x: jnp.asarray(x, float), model))

    def f(leaves):
        z = nk(treedef.unflatten(leaves), wl[5::9])
        return jnp.sum(z.real + 0.3 * z.imag)

    for i, (g, leaf) in enumerate(zip(jax.grad(f)(leaves), leaves)):
        h = 1e-6
        for j in np.ndindex(leaf.shape):
            up, dn = list(leaves), list(leaves)
            up[i], dn[i] = leaf.at[j].add(h), leaf.at[j].add(-h)
            assert g[j] == pytest.approx((f(up) - f(dn)) / (2 * h), rel=1e-4, abs=1e-7)


def test_vmap_over_parameter_sets_does_not_retrace(precision):
    traces = []

    @jax.jit
    def f(a):
        traces.append(1)
        return jax.vmap(lambda a: nk(Cauchy(a=a, b_um2=0.01), jnp.asarray(WL)))(a)

    assert f(jnp.linspace(1.4, 1.6, 8)).shape == (8, WL.size)
    f(jnp.linspace(1.5, 1.7, 8))
    assert len(traces) == 1


def test_cauchy_parameters_are_recovered(x64):
    wl = jnp.asarray(WL[10:])
    target = nk(Cauchy(a=1.46, b_um2=0.0035), wl).real
    f = lambda p: nk(Cauchy(a=p[0], b_um2=p[1]), wl).real - target  # noqa: E731
    p = jnp.array([1.6, 0.01])
    for _ in range(3):
        p = p - jnp.linalg.lstsq(jax.jacfwd(f)(p), f(p))[0]
    np.testing.assert_allclose(p, [1.46, 0.0035], atol=1e-9)
    assert units.m_to_eV(1e-6) == pytest.approx(1.23984, rel=1e-5)
