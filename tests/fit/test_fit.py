"""Fitting: parametric stacks, uncertainty, free form, joint, pointwise, batch and Fisher (FIT-01, 02, 04 to 06, 08 to 10)."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm
from scipy.optimize import curve_fit

import tmmax
from tmmax import ellipsometry as el
from tmmax import fit, io
from tmmax.materials import Cauchy, TaucLorentz, nk
from tmmax.optim import Param

WL = np.linspace(400e-9, 1000e-9, 61)
TRUE = {"materials[1].a": 1.9, "materials[1].b_um2": 0.02, "thickness[0]": 300e-9}
FREE = {
    "thickness[0]": Param(lower=50e-9, upper=1e-6, scale=1e-9),
    "materials[1].a": Param(lower=1.3, upper=2.5),
    "materials[1].b_um2": Param(lower=0.0, upper=0.1),
}


def film(d=300e-9, a=1.9, b=0.02, sub=1.52):
    return tmmax.make_stack([1.0, Cauchy(a=a, b_um2=b), sub], [d])


def make_data(stack, th=(0.0,), quantity="T", pol="s", noise=0.003, seed=0, wl=WL, shift=0.0):
    out = tmmax.spectrum(stack, wl, np.asarray(th) + shift, polarization="both" if quantity == "NCS" else pol)
    y = np.asarray(fit.QUANTITIES[quantity](out), float)
    y = y + noise * np.random.default_rng(seed).normal(size=y.shape)
    return fit.FitData(jnp.asarray(wl), jnp.asarray(th, float), jnp.asarray(y), jnp.full(y.shape, max(noise, 1e-6)))


def test_parameter_names_and_errors():
    s = film()
    names = fit.list_parameters(s)
    assert names["thickness"] == (1,) and names["materials[1].a"] == ()
    assert "layout" not in names
    for bad in ("materials[7].a", "thickness[4]"):
        with pytest.raises(ValueError):
            fit.make_model(s, {bad: Param()})
    with pytest.raises(ValueError, match="already"):
        fit.make_model(s, {"thickness": Param(), "thickness[0]": Param()})
    with pytest.raises(ValueError, match="quantity"):
        fit.make_model(s, {"thickness": Param()}, quantity="Q")
    with pytest.raises(ValueError, match="shape"):
        fit.bind(fit.make_model(s, FREE), make_data(s)._replace(y=jnp.zeros(3)))


@pytest.mark.parametrize("quantity", ["R", "T", "A", "RT", "NCS"])
def test_prediction_equals_spectrum(precision, quantity):
    s, th = film(), [0.0, 0.7]
    data = make_data(s, th, quantity, "p", noise=0.0)
    model = fit.make_model(s, {**FREE, "aoi_offset": Param(), "scale": Param(), "offset": Param()}, quantity=quantity, polarization="p")
    problem = fit.bind(model, data)
    np.testing.assert_allclose(fit.predict(model.start, problem), data.y, atol=precision.tol(1e-6, 1e-13))
    paired = fit.make_model(s, FREE, quantity=quantity, polarization="p", paired=True)
    points = fit.FitData(WL, np.full(WL.shape, 0.7), data.y[..., 1, :], data.sigma[..., 1, :])
    np.testing.assert_allclose(fit.predict(paired.start, fit.bind(paired, points)), points.y, atol=precision.tol(1e-6, 1e-13))
    fast = fit.make_model(s, FREE, quantity=quantity, polarization="p", data_wavelengths=WL)
    np.testing.assert_allclose(fit.predict(fast.start, fit.bind(fast, data)), data.y, atol=precision.tol(1e-6, 1e-13))


def test_jacobian_against_differences(x64):
    s = tmmax.make_stack([1.0, TaucLorentz(eps_inf=1.5, eg_eV=1.6, a_eV=[100.0], e0_eV=[3.6], c_eV=[2.0]), Cauchy(a=1.5), 1.52], [30e-9, 200e-9])
    names = [n for n in fit.list_parameters(s) if n.startswith("materials[1]")][:3]
    free = {n: Param() for n in [*names, "thickness", "aoi_offset", "scale", "offset", "materials[2].a"]}
    model = fit.make_model(s, free, quantity="RT", polarization="u")
    problem = fit.bind(model, make_data(s, [0.2, 0.6], "RT", "u"))
    J = jax.jacfwd(fit.residual)(model.start, problem)
    for name, value in model.start.items():
        for i in np.ndindex(*np.shape(value)):
            h = 1e-5 * max(abs(float(value[i])), 1e-9 if name == "thickness" else 1e-2)
            f = lambda sign: fit.residual({**model.start, name: value.at[i].add(sign * h)}, problem)  # noqa: E731, B023
            numeric = np.asarray(f(1) - f(-1)) / (2 * h)
            np.testing.assert_allclose(J[name][(slice(None), *i)], numeric, atol=2e-6 * np.abs(numeric).max(), err_msg=name)


@pytest.mark.parametrize("backend", ["lm", "scipy"])
def test_recovery(x64, backend):
    start = film(330e-9, 1.8, 0.01)
    res = fit.least_squares(fit.make_model(start, FREE), make_data(film()), backend=backend)
    for row in fit.parameter_table(res):
        assert abs(row.value - TRUE[row.name]) < 4 * row.stderr and row.ci_low < row.value < row.ci_high
    assert 0.6 < float(res.cov.s2) < 1.5
    if backend == "scipy":
        lm = fit.least_squares(fit.make_model(start, FREE), make_data(film()))
        for k in TRUE:
            assert float(lm.opt.params[k]) == pytest.approx(float(res.opt.params[k]), rel=1e-6)


def test_scan_angle_offset_and_no_retrace(x64):
    data = make_data(film(800e-9), [0.0, 0.8], shift=np.deg2rad(0.5))
    free = {**FREE, "thickness[0]": Param(lower=50e-9, upper=2e-6, scale=1e-9), "aoi_offset": Param(lower=-0.05, upper=0.05, scale=1e-2)}
    model = fit.make_model(film(400e-9, 1.85, 0.02), free)
    res = fit.least_squares(model, data, scan={"thickness[0]": np.linspace(300e-9, 1200e-9, 46)})
    assert float(res.opt.params["thickness[0]"]) == pytest.approx(800e-9, abs=4 * float(res.cov.se_x[-1]))
    assert float(res.opt.params["aoi_offset"]) == pytest.approx(np.deg2rad(0.5), abs=5e-3)
    from tmmax.optim import lm

    before = lm._run._cache_size()
    fit.least_squares(model, make_data(film(800e-9), [0.0, 0.8], seed=5), scan={"thickness[0]": np.linspace(300e-9, 1200e-9, 46)})
    assert lm._run._cache_size() == before


def test_linked_layers(x64):
    s = tmmax.make_stack([1.0, 2.3, 1.46, 2.3, 1.46, 1.52], [50e-9, 80e-9, 50e-9, 80e-9])
    truth = tmmax.make_stack([1.0, 2.3, 1.46, 2.3, 1.46, 1.52], [60e-9, 90e-9, 60e-9, 90e-9])
    res = fit.least_squares(fit.make_model(s, {"thickness": Param(lower=1e-9, link=["H", "L", "H", "L"], scale=1e-8)}), make_data(truth, noise=1e-4))
    d = res.opt.params["thickness"]
    assert float(d[0]) == float(d[2]) and float(d[1]) == float(d[3])
    np.testing.assert_allclose(d, truth.thickness, rtol=5e-3)
    assert res.names == ("thickness[0]", "thickness[1]", "thickness[2]", "thickness[3]")


def test_covariance_matches_scipy_and_units(x64):
    x = np.linspace(0, 1, 30)
    y = 2 + 3 * x + 0.1 * np.random.default_rng(0).normal(size=30)
    popt, pcov = curve_fit(lambda x, a, b: a + b * x, x, y)
    from tmmax.optim import lm_fit

    line = lambda p, d: p["a"] + p["b"] * d["x"] - d["y"]  # noqa: E731
    opt, cov = lm_fit(line, {"a": 0.0, "b": 0.0}, {"x": jnp.asarray(x), "y": jnp.asarray(y)})
    np.testing.assert_allclose(cov.cov_x, pcov, rtol=1e-6)
    data = make_data(film())
    a = fit.least_squares(fit.make_model(film(), FREE), data)
    b = fit.least_squares(fit.make_model(film(), {k: Param(scale=1e-9 if "thick" in k else 1.0) for k in FREE}), data)
    np.testing.assert_allclose(a.cov.se_x, b.cov.se_x, rtol=1e-5)


def test_reports(x64):
    s = film(20e-9, 2.0)
    data = make_data(s, noise=0.002)
    res = fit.least_squares(fit.make_model(s, {"thickness[0]": Param(lower=1e-9), "materials[1].a": Param(), "scale": Param()}), data)
    text = fit.format_report(res)
    assert "thickness[0]" in text and "WARNING high_correlation" in text
    assert any(i.kind == "high_correlation" for i in fit.diagnose(res))
    trusted, rescaled = (fit.parameter_table(res, absolute_sigma=f)[0].stderr for f in (True, False))
    assert rescaled / trusted == pytest.approx(float(res.cov.s2) ** 0.5, rel=1e-6)
    both = fit.least_squares(fit.make_model(film(), {"materials[1].a": Param(), "materials[2].n": Param(fixed=True)}), data)
    assert [r.fixed for r in fit.parameter_table(both)] == [False, True]
    blind = fit.least_squares(fit.make_model(film(), {"materials[1].a": Param(), "materials[1].k_edge_eV": Param(scale=1.0)}), data)
    assert any(i.kind == "rank_deficient" for i in fit.diagnose(blind)) and np.isfinite(blind.cov.cov_x).all()
    edge = fit.least_squares(fit.make_model(film(), {"materials[1].a": Param(lower=1.0, upper=1.92, transform="box")}), make_data(film(a=2.1)))
    assert any(i.kind == "at_bound" for i in fit.diagnose(edge))


def test_information_criteria():
    ic = fit.information_criteria(10.0, 20, 3, sigma_known=True)
    assert float(ic.aic) == pytest.approx(16) and float(ic.bic) == pytest.approx(10 + 3 * np.log(20)) and float(ic.aicc) == pytest.approx(17.5)
    other = fit.information_criteria(10.0, 20, 3, sigma_known=False)
    assert float(other.aic) == pytest.approx(20 * np.log(0.5) + 6)
    assert float(fit.rmse(jnp.asarray([3.0, 4.0]))) == pytest.approx(12.5**0.5)
    assert float(fit.reduced_chi2(jnp.ones(5), 2)) == pytest.approx(5 / 3)


def test_model_selection_prefers_the_right_cauchy(x64):
    free2 = {k: v for k, v in FREE.items()}
    free3 = {**free2, "materials[1].c_um4": Param(scale=1e-3)}
    simple = make_data(film(), noise=0.002)
    curved = make_data(tmmax.make_stack([1.0, Cauchy(a=1.9, b_um2=0.02, c_um4=0.004), 1.52], [300e-9]), noise=0.002)
    for data, better in ((simple, 0), (curved, 1)):
        bic = [float(fit.information_criteria_of(fit.least_squares(fit.make_model(film(), f), data), sigma_known=True).bic) for f in (free2, free3)]
        assert int(np.argmin(bic)) == better


def test_ellipsometry_metrics(x64):
    x = el.NCS(jnp.asarray([0.1, 0.2]), jnp.asarray([0.3, 0.1]), jnp.asarray([0.5, 0.4]))
    assert float(el.woollam_mse(x, x, 2)) == 0
    y = el.NCS(x.N + 0.001, x.C, x.S - 0.002)
    assert float(el.woollam_mse(y, x, 2)) == pytest.approx(1000 * np.sqrt(2 * 5e-6 / 4))
    a, b = el.PsiDelta(jnp.asarray(0.5), jnp.deg2rad(359.0)), el.PsiDelta(jnp.asarray(0.5), jnp.deg2rad(1.0))
    assert float(el.chi2_psi_delta(a, b, 0.01, np.deg2rad(1))) == pytest.approx(4)
    psi, delta, sp, sd = 0.4, 2.0, 1e-3, 3e-3
    f = lambda v: jnp.stack([jnp.cos(2 * v[0]), jnp.sin(2 * v[0]) * jnp.cos(v[1]), jnp.sin(2 * v[0]) * jnp.sin(v[1])])  # noqa: E731
    J = jax.jacfwd(f)(jnp.asarray([psi, delta]))
    np.testing.assert_allclose(jnp.stack(el.ncs_sigma(psi, delta, sp, sd)), np.sqrt((np.asarray(J) ** 2) @ np.array([sp**2, sd**2])), rtol=1e-12)


def test_psi_delta_measurement(x64):
    truth = tmmax.make_stack([1.0, Cauchy(a=1.45, b_um2=0.003), 3.88 + 0.02j], [120e-9])
    th, wl = np.deg2rad([60, 70]), np.linspace(400e-9, 800e-9, 21)
    out = el.evaluate(truth, wl, th)
    rng = np.random.default_rng(1)
    y = np.stack([out.psi + 1e-4 * rng.normal(size=out.psi.shape), out.delta + 1e-3 * rng.normal(size=out.psi.shape)])
    m = io.make_measurement(wl, th, y, np.array([1e-4, 1e-3])[:, None, None], quantity="psi_delta", layout="grid")
    free = {"thickness[0]": Param(lower=1e-9, scale=1e-9), "materials[1].a": Param(lower=1.2, upper=2.0)}
    start = tmmax.make_stack([1.0, Cauchy(a=1.5, b_um2=0.003), 3.88 + 0.02j], [100e-9])
    res = fit.least_squares(fit.make_model(start, free, quantity="NCS"), m)
    assert float(res.opt.params["thickness[0]"]) == pytest.approx(120e-9, abs=0.2e-9)
    with pytest.raises(ValueError, match="NCS"):
        fit.bind(fit.make_model(start, free, quantity="T"), m)
    t = io.make_measurement(wl, th, np.full((2, 21), 0.5), 0.01, layout="grid", polarization="p")
    with pytest.raises(ValueError, match="polarization"):
        fit.bind(fit.make_model(start, free, quantity="T", polarization="s"), t)
    with pytest.raises(ValueError, match="paired"):
        fit.bind(fit.make_model(start, free, quantity="T", polarization="p", paired=True), t)


def test_free_form(x64):
    knots = np.linspace(400e-9, 1000e-9, 9)
    truth = film()
    s = tmmax.make_stack([1.0, fit.Knots(wavelength_m=knots, n=np.full(9, 1.95), k=np.zeros(9)), 1.52], [300e-9])
    free = {"materials[1].n": Param(lower=1.3, upper=3.0), "materials[1].k": Param(lower=0.0, scale=1e-2, transform="box")}
    model = fit.make_model(s, free, quantity="RT", regularizers=(fit.smoothness("materials[1].n", "materials[1].k", weight=30.0),))
    res = fit.least_squares(model, make_data(truth, [0.0, 0.7], "RT", noise=1e-3))
    n = np.asarray(res.opt.params["materials[1].n"])
    assert np.sqrt(np.mean((n - nk(truth.materials[1], knots).real) ** 2)) < 4e-3
    assert (np.asarray(res.opt.params["materials[1].k"]) >= 0).all() and np.asarray(res.opt.params["materials[1].k"]).max() < 2e-3


def test_prior_rows(x64):
    model = fit.make_model(film(), {"thickness[0]": Param(scale=1e-9)}, regularizers=(fit.prior(**{"thickness[0]": (310e-9, 1e-12)}),))
    res = fit.least_squares(model, make_data(film()))
    assert float(res.opt.params["thickness[0]"]) == pytest.approx(310e-9, rel=1e-4)
    np.testing.assert_allclose(fit.sigma_relative(jnp.asarray([0.0, 1.0]), 0.03, 0.04), [0.04, 0.05])
    assert fit.sigma_absolute(jnp.zeros((2, 3)), 0.1).shape == (2, 3)


def test_film_on_substrate_against_byrnes(x64):
    s = fit.film_on_substrate(2.1 + 0.01j, 1.52, 400e-9, ambient=1.0, exit_medium=1.0)
    for wl in (500e-9, 733e-9):
        ref = tmm.inc_tmm("s", [1, 2.1 + 0.01j, 1.52, 1], [np.inf, 400e-9, 1e-3, np.inf], ["i", "c", "i", "i"], 0, wl)
        out = tmmax.spectrum(s, [wl], polarization="u")
        assert float(out.T[0, 0]) == pytest.approx(ref["T"], abs=1e-10) and float(out.R[0, 0]) == pytest.approx(ref["R"], abs=1e-10)


def _swanepoel_case(k=0.0, noise=0.0):
    wl = np.linspace(600e-9, 1500e-9, 901)
    a_si = Cauchy(a=3.4, b_um2=0.12)
    s = fit.film_on_substrate(a_si, 1.51, 1e-6)
    if k:
        s = fit.film_on_substrate(tmmax.Tabulated(jnp.asarray(wl), nk(a_si, wl).real, jnp.full(wl.shape, k)), 1.51, 1e-6)
    T = np.asarray(tmmax.spectrum(s, wl, polarization="u").T[0])
    return wl, T + noise * np.random.default_rng(0).normal(size=wl.size), a_si, s


def test_swanepoel(x64):
    wl, T, a_si, _ = _swanepoel_case()
    s = 1.51
    assert fit.substrate_index_from_transmission(2 * s / (s**2 + 1)) == pytest.approx(s)
    res = fit.swanepoel(wl, T, s)
    assert res.d == pytest.approx(1e-6, rel=0.01)
    np.testing.assert_allclose(res.n, nk(a_si, res.wavelength).real, rtol=0.02)
    # transparent-region relations of the paper, checked on the forward model
    assert np.allclose(res.T_max[res.kind == 1], 2 * s / (s**2 + 1), atol=2e-3)
    low = res.kind == -1
    M = 2 * s / res.T_min[low] - (s**2 + 1) / 2
    np.testing.assert_allclose(np.sqrt(M + np.sqrt(M**2 - s**2)), nk(a_si, res.wavelength[low]).real, rtol=2e-3)
    with pytest.raises(ValueError, match="fringes"):
        fit.swanepoel(wl[:30], T[:30], s)
    with pytest.raises(ValueError, match="ascending"):
        fit.swanepoel(wl[::-1], T, s)


def test_swanepoel_absorption_then_fit(x64):
    wl, T, a_si, _ = _swanepoel_case(k=2e-3)
    res = fit.swanepoel(wl, T, 1.51, with_absorption=True)
    middle = slice(2, -2)
    assert 1 / 1.3 < np.median(res.k[middle]) / 2e-3 < 1.3
    wl, T, a_si, truth = _swanepoel_case(noise=0.002)
    guess = fit.cauchy_start(fit.swanepoel(wl, np.convolve(np.pad(T, 5, "edge"), np.ones(11) / 11, "valid"), 1.51))
    start = fit.film_on_substrate(Cauchy(a=guess["a"], b_um2=guess["b_um2"]), 1.51, guess["d"])
    data = fit.FitData(wl, [0.0], T[None], np.full((1, wl.size), 0.002))
    free = {"thickness[0]": Param(lower=1e-7, scale=1e-9), "materials[1].a": Param(), "materials[1].b_um2": Param()}
    out = fit.least_squares(fit.make_model(start, free, polarization="u"), data)
    for row in fit.parameter_table(out):
        assert abs(row.value - {"thickness[0]": 1e-6, "materials[1].a": 3.4, "materials[1].b_um2": 0.12}[row.name]) < 4 * row.stderr


def test_joint_fit(x64):
    a, b = film(60e-9), film(500e-9)
    data = [make_data(a, seed=1), make_data(b, seed=2)]
    models = [fit.make_model(film(70e-9), FREE), fit.make_model(film(480e-9), FREE)]
    link = {"materials[1].a": "film.a", "materials[1].b_um2": "film.b"}
    sets = [fit.Dataset(m, d, sample=n, link=link, name=n) for m, d, n in zip(models, data, "AB")]
    res = fit.global_fit(sets)
    assert set(res.opt.params) == {"film.a", "film.b", "thickness[0]@A", "thickness[0]@B"}
    assert float(res.opt.params["thickness[0]@B"]) == pytest.approx(500e-9, abs=4 * dict(zip(res.names, res.cov.se_x))["thickness[0]@B"])
    single = fit.least_squares(models[0], data[0])
    assert dict(zip(res.names, res.cov.se_x))["film.a"] < dict(zip(single.names, single.cov.se_x))["materials[1].a"]
    assert sum(v for v, _ in fit.dataset_chi2(res).values()) == pytest.approx(float(res.opt.value), rel=1e-9)
    assert "film.a" in fit.format_report(res) and fit.parameter_table(res, absolute_sigma=True)
    only = fit.joint_model([sets[0]])[1]
    params = {"film.a": 1.85, "film.b": 0.01, "thickness[0]@A": 66e-9}
    np.testing.assert_allclose(
        fit.joint_residual(params, only),
        fit.residual({"materials[1].a": 1.85, "materials[1].b_um2": 0.01, "thickness[0]": 66e-9}, fit.bind(models[0], data[0])),
        atol=1e-13,
    )
    heavy = fit.joint_model([sets[0]._replace(weight=4.0)])[1]
    np.testing.assert_allclose(fit.joint_residual(params, heavy), 2 * fit.joint_residual(params, only), rtol=1e-12)
    bad = [sets[0], sets[1]._replace(model=fit.make_model(film(480e-9, a=1.7), FREE))]
    with pytest.raises(ValueError, match="start values"):
        fit.joint_model(bad)


def test_joint_fit_shares_one_spectrum(x64):
    s = film()
    T = make_data(s, [0.0], "T", "u", wl=WL[::2])
    N = make_data(s, [1.0, 1.2], "NCS", wl=WL[::3])
    link = {k: k for k in FREE}
    make = lambda sample: [  # noqa: E731
        fit.Dataset(fit.make_model(s, FREE, polarization="u"), T, sample=sample, link=link, name="T"),
        fit.Dataset(fit.make_model(s, FREE, quantity="NCS"), N, sample=sample, link=link, name="N"),
    ]
    shared, apart = fit.joint_model(make("S1"))[1], fit.joint_model(make(""))[1]
    assert len(shared.groups) == 1 and len(apart.groups) == 2
    params = {k: jnp.asarray(1.01 * v) for k, v in TRUE.items()}
    np.testing.assert_allclose(fit.joint_residual(params, shared), fit.joint_residual(params, apart), atol=1e-9)


def _pointwise_case():
    wl, th = np.linspace(350e-9, 800e-9, 24), np.deg2rad([55.0, 65.0, 75.0])
    absorber = TaucLorentz(eps_inf=2.0, eg_eV=1.8, a_eV=[80.0], e0_eV=[3.8], c_eV=[2.0])
    s = tmmax.make_stack([1.0, absorber, 3.9 + 0.02j], [40e-9])
    return s, make_data(s, th, "NCS", noise=1e-3, wl=wl), np.asarray(nk(absorber, wl))


def test_pointwise(x64):
    s, data, truth = _pointwise_case()
    res = fit.pointwise_nk(s, 1, data, 1.05 * truth, quantity="NCS")
    assert np.mean(np.abs(res.n - truth.real) < 3.5 * res.sigma_n) >= 0.9 and np.mean(np.abs(res.k - truth.imag) < 3.5 * res.sigma_k + 1e-6) >= 0.9
    assert (res.k >= 0).all() and (res.rank == 2).all() and fit.find_branch_jumps(res, max_jump=0.5).size == 0
    chunks = fit.pointwise_nk(s, 1, data, 1.05 * truth, quantity="NCS", batch_size=7)
    np.testing.assert_allclose(chunks.n, res.n, atol=1e-7)
    follow = fit.pointwise_nk(s, 1, data, 1.05 * truth, quantity="NCS", strategy="sequential", reverse=True)
    np.testing.assert_allclose(follow.n, res.n, atol=1e-5)
    smooth = fit.smooth_refine(res, s, 1, data, quantity="NCS", weight=20.0)
    rough = lambda n: float(np.sum(np.diff(np.asarray(n), 2) ** 2))  # noqa: E731
    assert rough(smooth.opt.params["materials[1].n"]) <= rough(res.n)
    with pytest.raises(ValueError, match="numbers per wavelength"):
        fit.pointwise_nk(s, 1, make_data(s, [0.0], "RT", wl=np.asarray(data.wavelength)), truth, quantity="RT")
    table = fit.to_material(res)
    np.testing.assert_allclose(nk(table, data.wavelength).real, res.n, rtol=1e-12)


@pytest.mark.parametrize("d", [2e-6, 5e-6, 20e-6])
def test_reflectometry(x64, d):
    wl = np.linspace(400e-9, 1000e-9, 1201)
    glass = Cauchy(a=1.5, b_um2=0.005)
    s = tmmax.make_stack([1.0, glass, 3.8], [d])
    R = tmmax.spectrum(s, wl).R[0]
    out = fit.fft_thickness(wl, R, n_film=glass)
    resolution = 0.5 / float(nk(glass, 400e-9).real / 400e-9 - nk(glass, 1000e-9).real / 1000e-9)
    assert abs(float(out.d) - d) < resolution
    assert fit.fringe_thickness(wl, R, n_film=glass) == pytest.approx(d, rel=0.05)
    model = fit.make_model(s.with_thickness(jnp.asarray([float(out.d)])), {"thickness[0]": Param(lower=1e-7, scale=1e-9)}, quantity="R")
    data = fit.FitData(wl, [0.0], R[None], np.full((1, wl.size), 1e-3))
    res = fit.refine_thickness(model, data, out.d)
    assert float(res.opt.params["thickness[0]"]) == pytest.approx(d, abs=1e-11)


def test_reflectometry_details(precision):
    wl = np.linspace(400e-9, 1000e-9, 601)
    s = tmmax.make_stack([1.0, 1.5, 3.8], [5e-6])
    R = jnp.stack([tmmax.spectrum(s.with_thickness(jnp.asarray([d])), wl).R[0] for d in (3e-6, 5e-6)])
    np.testing.assert_allclose(fit.fft_thickness(wl, R, n_film=1.5).d, [3e-6, 5e-6], rtol=0.03)
    np.testing.assert_allclose(fit.fft_thickness(wl, R, n_film=3.0).d, [1.5e-6, 2.5e-6], rtol=0.03)
    thin = tmmax.spectrum(s.with_thickness(jnp.asarray([20e-9])), wl).R[0]
    assert not float(fit.fft_thickness(wl, thin, n_film=1.5, d_min=1e-6).d) < 1e-6
    np.testing.assert_allclose(fit.calibrated_reflectance(jnp.asarray([30.0]), 60.0, 0.4, I_dark=10.0), [0.16], rtol=1e-5)


def _site_residual(params, site, shared):
    out = tmmax.spectrum(shared.with_thickness(params["d"][None]), jnp.asarray(WL)).T[0]
    return (out - site) / 1e-3


def test_batch_and_sequence(x64):
    s = film()
    d = 300e-9 * (1 + 0.05 * np.random.default_rng(0).normal(size=40))
    T = jax.vmap(lambda x: tmmax.spectrum(s.with_thickness(x[None]), jnp.asarray(WL)).T[0])(jnp.asarray(d))
    T = T + 1e-3 * np.random.default_rng(1).normal(size=T.shape)
    T = T.at[3].set(jnp.nan)
    specs = {"d": Param(lower=1e-8, upper=1e-6, scale=1e-9)}
    opt, cov = fit.fit_batch(_site_residual, {"d": 300e-9}, T, specs=specs, shared=s, max_steps=50)
    good = np.arange(40) != 3
    assert bool(opt.converged[good].all()) and not bool(opt.converged[3])
    assert np.mean(np.abs(np.asarray(opt.params["d"]) - d)[good] < 3.5 * np.asarray(cov.se_x)[good, 0]) > 0.95
    for chunk in (None, 7):
        again, _ = fit.fit_batch(_site_residual, {"d": 300e-9}, T, specs=specs, shared=s, max_steps=50, chunk_size=chunk)
        np.testing.assert_allclose(again.params["d"][good], opt.params["d"][good], rtol=1e-8)
    own = {"d": jnp.asarray(d)}
    per_site, _ = fit.fit_batch(_site_residual, own, T, specs=specs, shared=s, params_axis=0)
    np.testing.assert_allclose(per_site.params["d"][good], opt.params["d"][good], rtol=1e-7)

    grow = np.linspace(200e-9, 400e-9, 60)
    Tg = jax.vmap(lambda x: tmmax.spectrum(s.with_thickness(x[None]), jnp.asarray(WL)).T[0])(jnp.asarray(grow))
    seq, _ = fit.fit_sequence(_site_residual, {"d": 200e-9}, Tg, specs=specs, shared=s)
    np.testing.assert_allclose(seq.params["d"], grow, rtol=1e-6)
    cold, _ = fit.fit_batch(_site_residual, {"d": 200e-9}, Tg, specs=specs, shared=s)
    assert float(seq.n_steps.mean()) < float(cold.n_steps.mean())


FILM = film()


def _forward(params, wl, th):
    air, _, glass = FILM.materials
    stack = FILM.with_thickness(params["d"][None] * 1e-9).with_materials((air, Cauchy(a=params["a"], b_um2=0.02), glass))
    return tmmax.spectrum(stack, wl, th).T


def test_fisher(x64):
    x = jnp.linspace(1, 3, 7)
    F = fit.fisher_information(lambda p, x: p["a"] * x + p["b"], {"a": 2.0, "b": 1.0}, x, sigma=0.1)
    expected = np.array([[np.sum(x**2), np.sum(x)], [np.sum(x), 7]]) / 0.01
    np.testing.assert_allclose(F, expected, rtol=1e-12)
    p = {"a": jnp.asarray(1.9), "d": jnp.asarray(300.0)}
    wl = jnp.asarray(WL)
    pred = fit.predicted_uncertainty(_forward, p, wl, jnp.asarray([0.0]), sigma=0.003)
    res = fit.least_squares(
        fit.make_model(film(), {k: FREE[k] for k in ("materials[1].a", "thickness[0]")}),
        make_data(film(), noise=1e-9)._replace(sigma=jnp.full((1, WL.size), 0.003)),
        absolute_sigma=True,
    )
    np.testing.assert_allclose([pred.sigma["a"], pred.sigma["d"] * 1e-9], res.cov.se_x, rtol=1e-6)
    blind = fit.predicted_uncertainty(lambda p, x: p["a"] * x, {"a": 1.0, "z": 5.0}, x, sigma=1.0)
    assert np.isinf(blind.sigma["z"]) and np.isfinite(blind.sigma["a"])
    parts = jnp.stack([fit.fisher_information(_forward, p, wl, jnp.asarray([t]), sigma=0.003) for t in (0.0, 0.5, 1.2)])
    np.testing.assert_allclose(parts.sum(0), fit.fisher_information(_forward, p, wl, jnp.asarray([0.0, 0.5, 1.2]), sigma=0.003), rtol=1e-9)
    chosen = np.asarray(fit.select_measurements(parts, 2))
    assert len(set(chosen.tolist())) == 2
    assert fit.sensitivity_map(_forward, p, wl, jnp.asarray([0.0])).shape == (1, WL.size, 2)
    f = lambda t: jnp.linalg.slogdet(fit.fisher_information(_forward, p, wl, t[None], sigma=0.003))[1]  # noqa: E731
    g, h = jax.grad(f)(jnp.asarray(0.6)), 1e-5
    assert float(g) == pytest.approx(float(f(jnp.asarray(0.6 + h)) - f(jnp.asarray(0.6 - h))) / (2 * h), rel=1e-3)


@pytest.mark.slow
def test_coverage_of_the_interval(x64):
    s = film()
    clean = tmmax.spectrum(s, WL).T[0]
    noise = 1e-3 * np.random.default_rng(3).normal(size=(500, WL.size))
    opt, cov = fit.fit_batch(_site_residual, {"d": 300e-9}, clean + noise, specs={"d": Param(scale=1e-9)}, shared=s, absolute_sigma=True)
    inside = np.abs(np.asarray(opt.params["d"]) - 300e-9) < 1.645 * np.asarray(cov.se_x)[:, 0]
    assert 0.86 < inside.mean() < 0.94


def test_measurement_module_stays_light():
    code = "import sys, tmmax.io.measurements; print([m for m in ('pandas', 'matplotlib', 'scipy') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "pandas" not in out and "matplotlib" not in out
