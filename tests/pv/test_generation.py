"""Generation rate and collection models (PV-03, PV-04)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import pv
from tmmax.fields import absorption_coefficients, evaluate_absorption, layer_absorption
from tmmax.io import generation as files

WL = np.linspace(320e-9, 800e-9, 61)
STACK = [1.0, 1.5 + 1e-7j, 1.9 + 0.01j, 2.6 + 0.35j, 0.15 + 3.5j, 1.0]
D = [1e-3, 110e-9, 300e-9, 100e-9]
PVK = 2


def _stack():
    return tmmax.make_stack(STACK, D, incoherent=[1, 0, 0, 0])


def test_depth_integral_equals_jsc(precision):
    s = _stack()
    nodes = 40
    g = pv.generation_rate(s, WL, [0.0, 0.6], layers=(PVK,), points_per_layer=nodes, sampling="gauss")
    w = np.polynomial.legendre.leggauss(nodes)[1] / 2 * D[PVK]
    j = pv.Q * np.asarray(g.rate) @ w
    ref = pv.short_circuit_current(layer_absorption(s, WL, [0.0, 0.6], polarization="u"), WL, active_layers=PVK)
    np.testing.assert_allclose(j, ref, rtol=precision.tol(2e-4, 1e-8))
    assert g.z.shape == (nodes,) and g.layer_index.tolist() == [PVK] * nodes
    peak = float(g.rate.max()) * 1e-6
    assert 1e21 < peak < 2e22


def test_chunks_meshes_and_averages(precision):
    s = _stack()
    ref = pv.generation_rate(s, WL, [0.7], points_per_layer=5, chunk_size=1000)
    for chunk in (1, 7, 64):
        out = pv.generation_rate(s, WL, [0.7], points_per_layer=5, chunk_size=chunk)
        np.testing.assert_allclose(out.rate, ref.rate, rtol=precision.tol(1e-4, 1e-11))
    s_, p_ = (pv.generation_rate(s, WL, [0.7], points_per_layer=5, polarization=x).rate for x in "sp")
    np.testing.assert_allclose(ref.rate, (s_ + p_) / 2, rtol=precision.tol(1e-4, 1e-11))
    if precision.x64:  # float32 metres cannot place a mesh behind 1 mm of glass
        mesh = pv.generation_rate(s, WL, [0.7], z=ref.z[jnp.array([11, 12])])
        np.testing.assert_allclose(mesh.rate, ref.rate[:, jnp.array([11, 12])], rtol=1e-6)


def test_memory_and_gradient(x64):
    s = tmmax.make_stack(STACK, D)
    wl = np.linspace(320e-9, 800e-9, 512)
    size = lambda c: (
        jax.jit(  # noqa: E731
            lambda s: pv.generation_rate(s, wl, chunk_size=c).rate
        )
        .lower(s)
        .compile()
        .memory_analysis()
        .temp_size_in_bytes
    )
    assert size(16) < 0.3 * size(512)
    base = _stack()
    w = jnp.asarray(np.polynomial.legendre.leggauss(30)[1] / 2)

    def current(d):
        t = base.thickness.at[PVK].set(d)
        g = pv.generation_rate(base.with_thickness(t), WL, layers=(PVK,), points_per_layer=30, sampling="gauss", remat=True)
        return pv.Q * d * (g.rate[0] @ w)

    d = base.thickness[PVK]
    assert float(jax.grad(current)(d)) == pytest.approx(float((current(d + 1e-12) - current(d - 1e-12)) / 2e-12), rel=1e-4)


def test_files_round_trip(tmp_path, precision):
    g = pv.generation_rate(_stack(), WL, layers=(PVK,), points_per_layer=6)
    for fmt in ("csv", "npz"):
        path = tmp_path / f"g.{fmt}"
        files.save_generation(path, g, fmt=fmt, layer_names=["glass", "TCO", "PVK", "Ag"], metadata={"note": "x"})
        z, index, rate, header = files.load_generation(path)
        np.testing.assert_allclose(z, g.z, rtol=1e-6)
        np.testing.assert_allclose(rate, g.rate, rtol=1e-6)
        assert index.tolist() == [PVK] * 6 and header["note"] == "x"
    with pytest.raises(ValueError, match="rate_unit"):
        files.save_generation(tmp_path / "h.csv", g, rate_unit="1/s")


MODELS = [
    pv.ConstantCollection(0.7),
    pv.StepCollection(20e-9, 250e-9),
    pv.ExponentialCollection(60e-9),
    pv.ExponentialCollection(60e-9, 300e-9),
    pv.ExponentialCollection(5e-9, 120e-9),
    pv.ExcitonDiffusionCollection(30e-9),
    pv.ExcitonDiffusionCollection(30e-9, side="front"),
    pv.ExcitonDiffusionCollection(500e-9, electrode="blocking"),
    pv.ExcitonDiffusionCollection(500e-9, 0.8, side="front", electrode="blocking"),
    pv.TabulatedCollection(np.array([0, 100e-9, 300e-9]), np.array([0.2, 1.0, 0.5])),
]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_collection_integrals_vs_quadrature(precision, model):
    s = tmmax.make_stack(STACK, D)
    c = absorption_coefficients(s, WL[::20], [0.0, 0.6], polarization="p")
    x, w = np.polynomial.legendre.leggauss(60)
    d, total = D[PVK], 0.0
    edges = np.unique([0, 20e-9, 100e-9, 120e-9, 250e-9, d])
    for a, b in zip(edges[:-1], edges[1:]):
        z = (a + b) / 2 + (b - a) / 2 * x
        f = np.asarray(model.profile(jnp.asarray(z), d))
        assert (f >= -1e-6).all() and (f <= 1 + 1e-6).all()
        total = total + np.asarray(evaluate_absorption(c, jnp.full(60, PVK), z)) @ (f * w) * (b - a) / 2
    np.testing.assert_allclose(model.weighted_integral(c, PVK), total, rtol=precision.tol(2e-3, 1e-9))


def test_eqe_iqe_and_limits(x64):
    s = tmmax.make_stack(STACK, D)
    c = absorption_coefficients(s, WL)
    out = layer_absorption(s, WL)
    ideal = pv.eqe(out, WL, active_layers=PVK)
    np.testing.assert_allclose(ideal.eqe, out.A[..., PVK], atol=1e-14)
    np.testing.assert_allclose(ideal.iqe, 1, rtol=1e-12)
    for model in (pv.ExponentialCollection(1.0), pv.ExcitonDiffusionCollection(1e-3, electrode="blocking")):
        np.testing.assert_allclose(pv.eqe(c, WL, active_layers=PVK, collection=model).eqe, ideal.eqe, rtol=1e-6)
    linear = pv.eqe(c, WL, active_layers=PVK, collection=pv.ExcitonDiffusionCollection(1.0)).eqe
    table = pv.TabulatedCollection(np.array([0, D[PVK]]), np.array([0.0, 1.0]))
    np.testing.assert_allclose(linear, pv.eqe(c, WL, active_layers=PVK, collection=table).eqe, rtol=1e-8)
    short, long = (pv.eqe(c, WL, active_layers=PVK, collection=pv.ExponentialCollection(L)) for L in (20e-9, 80e-9))
    assert (short.eqe < long.eqe).all() and (long.iqe <= 1).all()
    assert (pv.apparent_iqe(long.eqe, out.R) <= pv.iqe_from_measured_eqe(long.eqe, long.a_active) + 1e-12).all()
    assert float(pv.current_from_eqe(ideal.eqe, WL)[0]) == pytest.approx(float(pv.short_circuit_current(out, WL, active_layers=PVK)[0]), rel=1e-12)
    with pytest.raises(TypeError, match="absorption_coefficients"):
        pv.eqe(out, WL, active_layers=PVK, collection=pv.ExponentialCollection(1e-8))


def test_short_lengths_do_not_overflow(f32):
    c = absorption_coefficients(tmmax.make_stack(STACK, D), WL)
    for model in (pv.ExcitonDiffusionCollection(0.5e-9), pv.ExponentialCollection(0.5e-9, 300e-9)):
        out = model.weighted_integral(c, PVK)
        assert np.isfinite(out).all() and (out > 0).all()


def test_diffusion_length_is_recovered(x64):
    c = absorption_coefficients(tmmax.make_stack(STACK, D), WL)
    model = lambda L: pv.ExcitonDiffusionCollection(L).weighted_integral(c, PVK).ravel()  # noqa: E731
    target = model(10e-9)
    log_L = jnp.log(20e-9)
    for _ in range(10):
        J, r = jax.jacfwd(lambda x: model(jnp.exp(x)))(log_L), model(jnp.exp(log_L)) - target
        log_L = log_L - (J @ r) / (J @ J)
    assert float(jnp.exp(log_L)) == pytest.approx(10e-9, rel=1e-4)
