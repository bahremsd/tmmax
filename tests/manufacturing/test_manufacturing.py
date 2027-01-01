"""Error models, Monte Carlo, propagation, yield and index errors (MFG-02 to MFG-07) and GDD tolerances (UF-07)."""

import dataclasses
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

import tmmax
from tmmax import manufacturing as mf
from tmmax import ultrafast as uf
from tmmax.materials import Cauchy

KEY = jax.random.key(0)
D = np.array([50e-9, 80e-9, 55e-9, 75e-9])
IDS = np.array([1, 2, 1, 2])
MODELS = {
    "relative": mf.RelativeNormal(0.02),
    "absolute": mf.AbsoluteNormal(np.array([1e-9, 2e-9, 1e-9, 5e-10])),
    "relative uniform": mf.RelativeUniform(0.03),
    "absolute uniform": mf.AbsoluteUniform(1e-9),
    "material": mf.MaterialScale(np.array([0.0, 0.01, 0.03])),
    "global": mf.GlobalScale(0.01),
    "drift": mf.RateDrift(0.02, 0.8),
    "all": mf.Compose((mf.RelativeNormal(0.01), mf.MaterialScale(0.01), mf.AbsoluteNormal(5e-10), mf.RateDrift(0.01, 0.5))),
}


def mirror(pairs=8, hi=2.3, lo=1.45, wl0=550e-9):
    return tmmax.make_stack([1.0, *([hi, lo] * pairs), 1.52], [wl0 / 4 / hi, wl0 / 4 / lo] * pairs)


@pytest.mark.parametrize("name", list(MODELS))
def test_moments(x64, name):
    n, model = 20000, MODELS[name]
    mf.check_error_model(model, D, IDS)
    x = np.asarray(mf.sample_thicknesses(model, KEY, D, n_samples=n, material_ids=IDS)) * 1e9
    C = np.asarray(mf.error_covariance(model, D, IDS)) * 1e18
    d = np.asarray(D) * 1e9
    assert (np.abs(x.mean(0) - d) < 4 * np.sqrt(np.diag(C) / n) + 1e-9).all()
    noise = np.sqrt((np.outer(np.diag(C), np.diag(C)) + C**2) / n)
    assert (np.abs(np.cov(x.T) - C) < 5 * noise + 0.02 * np.abs(C).max()).all()


def test_drift_follows_the_deposition_order(x64):
    d = jnp.full(6, 1e-7)
    drift = mf.RateDrift(jnp.asarray(0.01), 0.9)
    exit_first, inc_first = (mf.error_covariance(drift, d, deposition_order=o) for o in ("from_exit", "from_incidence"))
    np.testing.assert_allclose(exit_first, inc_first, rtol=1e-12)  # stationary: only the lag matters
    order = [0, 2, 4, 1, 3, 5]
    c = np.asarray(mf.error_covariance(drift, d, deposition_order=order))
    assert c[0, 2] == pytest.approx(c[0, 0] * 0.9) and c[0, 1] == pytest.approx(c[0, 0] * 0.9**3)
    a = mf.sample_thicknesses(drift, KEY, d, n_samples=5)
    b = mf.sample_thicknesses(drift, KEY, d, n_samples=5, deposition_order="from_incidence")
    np.testing.assert_allclose(a, b[:, ::-1], rtol=1e-12)
    with pytest.raises(ValueError, match="permutation"):
        mf.error_covariance(drift, d, deposition_order=[0, 0, 1, 2, 3, 4])


def test_nested_samples_bounds_and_keys():
    big, small = (mf.sample_thicknesses(MODELS["all"], KEY, D, n_samples=n, material_ids=IDS) for n in (500, 100))
    np.testing.assert_array_equal(big[:100], small)
    np.testing.assert_array_equal(big[40:60], mf.sample_thicknesses(MODELS["all"], KEY, D, n_samples=20, material_ids=IDS, sample_offset=40))
    u = mf.sample_thicknesses(mf.RelativeUniform(0.1), KEY, D, n_samples=1000)
    assert (jnp.abs(u / D - 1) <= 0.1 * (1 + 1e-6)).all()
    assert (mf.sample_thicknesses(mf.RelativeNormal(5.0), KEY, D, n_samples=100) >= 0).all()
    old = mf.sample_thicknesses(mf.RelativeNormal(0.1), jax.random.PRNGKey(0), D, n_samples=3)
    assert old.shape == (3, 4)
    preset = mf.quartz_crystal_errors(tooling_sigma_rel=0.01, noise_sigma_m=1e-10)
    assert mf.sample_thicknesses(preset, KEY, D, n_samples=2, material_ids=IDS).shape == (2, 4)
    timer = mf.time_monitoring_errors(rate_sigma_rel=0.01, rate_drift_rho=0.9, shutter_delay_sigma_s=0.1, rate_m_per_s=1e-10)
    assert mf.sample_thicknesses(timer, KEY, D, n_samples=2).shape == (2, 4)


@pytest.mark.parametrize(
    ("model", "match"),
    [
        (mf.RelativeNormal(2.0), "fractions"),
        (mf.AbsoluteNormal(1.0), "metres"),
        (mf.RelativeNormal(-0.1), "negative"),
        (mf.RelativeNormal(jnp.ones(3) * 0.01), "layers"),
        (mf.RateDrift(0.01, 1.0), "rho"),
        (mf.MaterialScale(jnp.ones(2) * 0.01), "material 2"),
    ],
)
def test_error_model_checks(model, match):
    with pytest.raises(ValueError, match=match):
        mf.check_error_model(model, D, IDS)


def _linear(d, a):
    return {"x": jnp.dot(a, d) * 1e9}


def test_monte_carlo_statistics(x64):
    a = jnp.asarray([1.0, -2.0, 0.5, 3.0])
    run = lambda **kw: mf.monte_carlo(_linear, D, mf.RelativeNormal(0.01), KEY, data=a, **kw)  # noqa: E731
    full = run(n_samples=20000, batch_size=1000, return_samples=True)
    stream = run(n_samples=20000, batch_size=999, quantiles=None)
    for name in ("mean", "std", "sem", "mad"):
        assert float(getattr(stream, name)["x"]) == pytest.approx(float(getattr(full, name)["x"]), rel=1e-10)
    np.testing.assert_allclose(full.std["x"], np.std(np.asarray(full.samples["x"]), ddof=1), rtol=1e-12)
    np.testing.assert_allclose(full.quantiles["x"], np.quantile(np.asarray(full.samples["x"]), [0.05, 0.5, 0.95]), rtol=1e-12)
    C = mf.error_covariance(mf.RelativeNormal(0.01), D)
    expected = float(jnp.sqrt(a @ C @ a)) * 1e9
    assert float(full.std["x"]) == pytest.approx(expected, rel=3 / np.sqrt(2 * 20000))
    assert abs(float(full.mean["x"] - full.nominal["x"])) < 4 * float(full.sem["x"])
    np.testing.assert_array_equal(run(n_samples=50, return_samples=True).thickness, full.thickness[:50])
    zero = mf.monte_carlo(_linear, D, mf.RelativeNormal(0.0), KEY, data=a, n_samples=10)
    assert float(zero.std["x"]) < 1e-12 and float(zero.mad["x"]) < 1e-12


def test_monte_carlo_gradient_and_cache(x64):
    a = jnp.ones(4)
    f = lambda s: mf.monte_carlo(lambda_square, D, mf.RelativeNormal(s), KEY, data=a, n_samples=64, quantiles=None).mean  # noqa: E731
    g, h = jax.grad(f)(0.02), 1e-6
    assert float(g) == pytest.approx(float(f(0.02 + h) - f(0.02 - h)) / (2 * h), rel=1e-6)
    assert np.isfinite(jax.grad(lambda s: mf.monte_carlo(lambda_square, D, mf.RelativeNormal(s), KEY, data=a, n_samples=8, quantiles=None).std)(0.0))
    module = sys.modules["tmmax.manufacturing.monte_carlo"]

    module._run.clear_cache()
    for seed in range(3):
        mf.monte_carlo(lambda_square, (1 + seed) * D, mf.RelativeNormal(0.01 * seed), jax.random.key(seed), data=a, n_samples=16)
    assert module._run._cache_size() == 1


def lambda_square(d, a):
    return jnp.sum((a * d * 1e9) ** 2)


def test_memory_helper():
    n = mf.check_mc_memory(_linear, D, n_samples=1000, data=jnp.ones(4))
    assert n == 1000 * jnp.zeros(()).dtype.itemsize
    with pytest.warns(UserWarning, match="GiB"):
        mf.check_mc_memory(_linear, D, n_samples=1000, data=jnp.ones(4), limit_bytes=10)


def test_legacy_statistic(x64):
    """The mean absolute deviation is what thickness_sensitivity reports for its own samples."""
    s = mirror(3)
    wl, th = jnp.linspace(500e-9, 600e-9, 5), jnp.asarray([0.0])
    out = mf.monte_carlo_spectrum(s, wl, th, mf.AbsoluteNormal(2e-9), KEY, n_samples=300, return_samples=True)
    direct = jnp.mean(jnp.abs(out.samples.R - out.nominal.R), 0)
    np.testing.assert_allclose(out.mad.R, direct, rtol=1e-12)
    one = tmmax.spectrum(s.with_thickness(out.thickness[7]), wl, th)
    np.testing.assert_allclose(out.samples.R[7], one.R, rtol=1e-12)


def test_jacobian_and_linear_theory(x64):
    s, wl = mirror(4), jnp.linspace(480e-9, 640e-9, 9)
    obs = mf.SpectrumObservable(s, wl, jnp.asarray([0.3]))
    J = mf.thickness_jacobian(obs, s.thickness)
    h = 1e-13
    for j in (0, 5):
        e = jnp.zeros(8).at[j].set(h)
        numeric = (obs(s.thickness + e).R - obs(s.thickness - e).R) / (2 * h)
        np.testing.assert_allclose(J.R[..., j], numeric, atol=2e-6 * np.abs(numeric).max())
    back = mf.thickness_jacobian(obs, s.thickness, mode="rev")
    np.testing.assert_allclose(back.T, J.T, atol=1e-8 * np.abs(J.T).max())
    v = jnp.linspace(-1e-10, 1e-10, 8)
    np.testing.assert_allclose(mf.directional_shift(obs, s.thickness, v).R, J.R @ v, rtol=1e-9)
    np.testing.assert_allclose(mf.thickness_jacobian(obs, s.thickness, relative=True).R, J.R * s.thickness, rtol=1e-12)
    ids = s.layout[1:-1]
    for model in (mf.RelativeNormal(0.001), mf.MaterialScale(0.001)):
        std = mf.linear_error_std(J, mf.error_covariance(model, s.thickness, ids))
        mc = mf.monte_carlo_spectrum(s, wl, jnp.asarray([0.3]), model, KEY, n_samples=20000, quantiles=None)
        big = np.asarray(std.R) > 0.2 * np.asarray(std.R).max()
        np.testing.assert_allclose(np.asarray(std.R)[big], np.asarray(mc.std.R)[big], rtol=0.05)
    rank = mf.layer_sensitivity_ranking(jnp.asarray([[1.0, 5.0, 2.0], [0.0, 1.0, 9.0]]), jnp.ones(3))
    assert rank.order.tolist() == [2, 1, 0]
    first = mf.layer_sensitivity_ranking(
        jnp.asarray([[1.0, 5.0, 2.0], [0.0, 1.0, 9.0]]), jnp.ones(3), reduce="max", band_mask=jnp.asarray([True, False])
    )
    assert first.order.tolist() == [1, 2, 0]


def test_second_order_shift(x64):
    wl0 = 550e-9
    layer = lambda n: tmmax.make_stack([1.0, n, 1.52], [wl0 / 4 / n])  # noqa: E731
    for n, sign in ((2.3, -1), (np.sqrt(1.52), 1)):  # a maximum of R falls, a minimum rises
        s = layer(n)
        f = lambda d, s=s: tmmax.spectrum(s.with_thickness(d), [wl0]).R[0, 0]  # noqa: E731
        assert abs(float(mf.thickness_jacobian(f, s.thickness)[0]) * 1e-9) < 1e-9
        assert np.sign(float(mf.second_order_mean_shift(f, s.thickness, 1e-9))) == sign
    s = mirror(6)
    f = lambda d: tmmax.spectrum(s.with_thickness(d), [wl0]).R[0, 0]  # noqa: E731
    sigma = 0.01 * s.thickness
    shift = float(mf.second_order_mean_shift(f, s.thickness, sigma))
    assert shift == pytest.approx(float(mf.second_order_mean_shift(f, s.thickness, covariance=jnp.diag(sigma**2))), rel=1e-8)
    mc = mf.monte_carlo(f, s.thickness, mf.RelativeNormal(0.01), KEY, n_samples=20000, quantiles=None)
    assert float(mc.mean - mc.nominal) == pytest.approx(shift, abs=4 * float(mc.sem) + 0.05 * abs(shift))
    with pytest.raises(ValueError):
        mf.second_order_mean_shift(f, s.thickness)


def _toy(d):
    return {"x": d[0] * 1e9}


def test_yield_against_the_normal_distribution(x64):
    limit = (mf.ScalarLimit("x", 49.5, 51.0),)
    args = _toy, D[:1], mf.RelativeNormal(0.02), KEY, limit, jnp.zeros(1)
    out = mf.yield_estimate(*args, n_samples=20000)
    exact = norm.cdf(1.0) - norm.cdf(-0.5)
    assert float(out.yield_) == pytest.approx(exact, abs=3.5 * np.sqrt(exact * (1 - exact) / 20000))
    assert float(out.lo) < float(out.yield_) < float(out.hi)
    error = [abs(float(mf.smooth_yield(*args, n_samples=20000, temperature=t)) - float(out.yield_)) for t in (1e-1, 1e-2, 1e-3, 1e-4)]
    assert error[-1] < 0.005 and error[0] > error[-1]
    f = lambda d: mf.smooth_yield(_toy, d, mf.RelativeNormal(0.02), KEY, limit, jnp.zeros(1), n_samples=500, temperature=0.1)  # noqa: E731
    assert float(jax.grad(f)(jnp.asarray([49e-9]))[0]) > 0 > float(jax.grad(f)(jnp.asarray([52e-9]))[0])
    h = 1e-13
    assert float(jax.grad(f)(D[:1])[0]) == pytest.approx(float(f(D[:1] + h) - f(D[:1] - h)) / (2 * h), rel=1e-5)


def test_wilson_interval_coverage():
    x = np.random.default_rng(0).binomial(200, 0.9, 300) / 200
    lo, hi = mf.wilson_interval(jnp.asarray(x), 200)
    assert 0.91 <= np.mean((np.asarray(lo) <= 0.9) & (np.asarray(hi) >= 0.9)) <= 0.99


def test_spec_windows(x64):
    s, wl, th = mirror(8), jnp.linspace(500e-9, 600e-9, 21), jnp.asarray([0.0, 0.3])
    obs = mf.SpectrumObservable(s, wl, th)
    good = mf.SpecWindow(530e-9, 570e-9, lower=0.9, quantity="R")
    assert float(mf.SpecObservable(obs, wl, th, (good,))(s.thickness)) == 1
    assert float(mf.SpecObservable(obs, wl, th, (good, mf.SpecWindow(545e-9, 555e-9, upper=0.0)))(s.thickness)) == 0
    for bad in (mf.SpecWindow(100e-9, 200e-9), mf.SpecWindow(530e-9, 570e-9, angle=1.0), mf.SpecWindow(5e-7, 6e-7, lower=1.0, upper=0.5)):
        with pytest.raises(ValueError):
            mf.check_spec(wl, th, (bad,))
    y = mf.yield_estimate(obs, s.thickness, mf.RelativeNormal(0.01), KEY, (good,), wl, angles=th, n_samples=200)
    assert 0 <= float(y.yield_) <= 1


def test_index_errors(x64):
    s, wl = mirror(10), jnp.linspace(400e-9, 800e-9, 801)
    p = mf.prepare_index_stack(s)
    np.testing.assert_array_equal(tmmax.spectrum(p, wl).R, tmmax.spectrum(s, wl).R)
    obs = mf.IndexObservable(p, wl)
    nominal, delta = obs.nominal(), 0.01
    np.testing.assert_allclose(obs(nominal).R, tmmax.spectrum(s, wl).R, rtol=1e-12)

    def centre(R):
        R, x = np.asarray(R[0]), np.asarray(wl)
        inside = np.flatnonzero(R > 0.5 * R.max())
        i, j = inside[0], inside[-1]
        half = 0.5 * R.max()
        left = np.interp(half, [R[i - 1], R[i]], [x[i - 1], x[i]])
        right = np.interp(half, [R[j + 1], R[j]], [x[j + 1], x[j]])
        return 2 / (1 / left + 1 / right)

    film = jnp.asarray([0.0, 1.0, 1.0, 0.0])
    index = obs(nominal._replace(dn=delta * film)).R
    thick = obs(nominal._replace(d=nominal.d * (1 + delta))).R
    assert centre(index) / centre(obs(nominal).R) - 1 == pytest.approx(delta, rel=0.02)
    # the peak of (HL)^p depends only on nH/nL, so it stays; the side lobes see the changed surfaces
    assert float(jnp.abs(index - thick).max()) > 1e-4
    f = lambda x: obs(nominal._replace(dn=x * film)).R[0, 180]  # noqa: E731
    assert float(jax.grad(f)(0.0)) == pytest.approx(float(f(1e-6) - f(-1e-6)) / 2e-6, rel=1e-6)


def test_index_sampler_and_split(x64):
    dn, dk = mf.sample_index_offsets(mf.MaterialIndexOffset(0.01, 0.05), KEY, n_samples=20000, n_slots=3, active=[False, True, True])
    assert (dn[:, 0] == 0).all() and float(dn[:, 1].std()) == pytest.approx(0.01, rel=0.03) and float(dk[:, 2].std()) == pytest.approx(0.05, rel=0.03)
    twice, _ = mf.sample_index_offsets(mf.MaterialIndexOffset(0.02), KEY, n_samples=100, n_slots=3, active=[False, True, True])
    np.testing.assert_allclose(twice, 2 * dn[:100], rtol=1e-12)
    s = tmmax.make_stack([1.0, "SiO2", "SiO2"], [100e-9])
    assert len(mf.prepare_index_stack(s).materials) == 2
    apart = mf.prepare_index_stack(s, split=(0,))
    assert len(apart.materials) == 3 and int(apart.layout[1]) == 2 and int(apart.layout[2]) == 1


def test_joint_errors(x64):
    s, wl = mirror(6), jnp.linspace(450e-9, 500e-9, 11)
    p = mf.prepare_index_stack(s, split="all")
    obs = mf.IndexObservable(p, wl)
    active = jnp.arange(len(p.materials)) >= len(s.materials)
    errors = mf.JointErrors(mf.RelativeNormal(0.01), mf.LayerIndexNoise(0.0), active)
    a = mf.monte_carlo(obs, obs.nominal(), errors, KEY, n_samples=200)
    b = mf.monte_carlo(obs, obs.nominal(), dataclasses.replace(errors, index=mf.LayerIndexNoise(0.01)), KEY, n_samples=200)
    assert float(b.std.R.mean()) > float(a.std.R.mean()) > 0
    only = mf.monte_carlo(obs, obs.nominal(), mf.JointErrors(None, None, active), KEY, n_samples=5)
    assert float(only.std.R.max()) < 1e-14
    graded = mf.IndexObservable(mf.prepare_index_stack(s, n_sub=4), wl, n_sub=4)
    np.testing.assert_allclose(graded(graded.nominal()).R, tmmax.spectrum(s, wl).R, atol=1e-12)
    slope = mf.JointErrors(None, mf.Inhomogeneity(0.02), jnp.ones(len(graded.stack.materials), bool))
    assert float(mf.monte_carlo(graded, graded.nominal(), slope, KEY, n_samples=50).std.R.max()) > 1e-4


def test_model_parameter_errors(x64):
    s = tmmax.make_stack([1.0, Cauchy(a=2.0, b_um2=0.02), 1.52], [500e-9])
    wl = jnp.linspace(500e-9, 700e-9, 11)
    obs = mf.IndexObservable(mf.prepare_index_stack(s), wl)
    zero = jax.tree_util.tree_map(lambda x: 0.0, s.materials)
    sigma = (zero[0], dataclasses.replace(zero[1], a=0.01), zero[2])
    out = mf.monte_carlo(obs, obs.nominal(), mf.JointErrors(None, mf.ParamOffset(sigma), jnp.ones(3, bool)), KEY, n_samples=4000, quantiles=None)
    f = lambda a: tmmax.spectrum(s.with_materials((s.materials[0], Cauchy(a=a, b_um2=0.02), s.materials[2])), wl).R  # noqa: E731
    slope = jax.jacfwd(f)(2.0)
    big = np.abs(np.asarray(slope)) > 0.5 * np.abs(np.asarray(slope)).max()
    np.testing.assert_allclose(np.asarray(out.std.R)[big], np.abs(np.asarray(slope))[big] * 0.02, rtol=0.1)


def _chirped():
    centre = np.linspace(700e-9, 900e-9, 6)
    return tmmax.make_stack([1.0, *([2.3, 1.45] * 6), 1.52], np.stack([centre / 9.2, centre / 5.8], 1).ravel())


def test_gdd_tolerance(x64):
    s = _chirped()
    obs = uf.dispersion_observable(s, omegas=jnp.linspace(2.2, 2.5, 5), field="gdd")
    out = uf.gdd_tolerance(obs, mf.AbsoluteNormal(5e-11), KEY, n_samples=4000)
    ratio = np.asarray(out.mc.std / out.std_linear)
    assert (0.94 < ratio).all() and (ratio < 1.06).all()
    h = 1e-13
    e = jnp.zeros(12).at[3].set(h)
    np.testing.assert_allclose(out.jacobian[..., 3], (obs(s.thickness + e) - obs(s.thickness - e)) / (2 * h), rtol=1e-4)
    mask = jnp.arange(12) % 2 == 0
    shift = uf.systematic_shift(obs, 1e-3, material_mask=mask)
    np.testing.assert_allclose(shift, out.jacobian @ (1e-3 * s.thickness * mask), rtol=1e-9)
    double = uf.gdd_tolerance(obs, mf.AbsoluteNormal(1e-10))
    np.testing.assert_allclose(double.std_linear, 2 * out.std_linear, rtol=1e-12)
    C = mf.error_covariance(mf.AbsoluteNormal(5e-11), s.thickness)
    f = lambda x: uf.gdd_sigma_penalty(x * 1e-9, (obs, C, None, 1.0))  # noqa: E731
    x = s.thickness * 1e9
    g, h = jax.grad(f)(x), 1e-3
    e = jnp.zeros(12).at[5].set(h)
    assert float(g[5]) == pytest.approx(float(f(x + e) - f(x - e)) / (2 * h), rel=1e-4)
