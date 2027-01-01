"""Monitor signals, monitored runs and shifts by temperature and moisture (MFG-11 to MFG-14)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import manufacturing as mfg
from tmmax.experimental import manufacturing as xmfg
from tmmax.materials import ThermoOptic, constant

WL0 = 600e-9
H, L = WL0 / 4 / 2.3, WL0 / 4 / 1.45


class _Stacks:
    """Built on demand, in the precision of the running test."""

    @property
    def mirror(self):
        return tmmax.make_stack([1.0, *[2.3, 1.45] * 4, 2.3, 1.52], [*[H, L] * 4, H])

    @property
    def cavity(self):
        return tmmax.make_stack([1.0, *[2.3, 1.45] * 3, 2.3, 2.3, *[1.45, 2.3] * 3, 1.52], [*[H, L] * 3, H, H, *[L, H] * 3])

    @property
    def lossy(self):
        return tmmax.make_stack([1.0, 1.45, 0.1 + 3.5j, 2.3 + 0.01j, 1.52], [120e-9, 15e-9, 70e-9])


S = _Stacks()


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("quantity", ["R", "T"])
def test_closed_form_equals_the_solver(precision, pol, quantity):
    m = mfg.MonitorConfig(633e-9, 0.4, pol, quantity)
    eta, q, k0 = mfg.monitoring.growth_state(S.lossy, m)
    d = jnp.linspace(0, 200e-9, 31)
    bc = jnp.stack([jnp.ones_like(eta[-1]), eta[-1]])
    for layer in (2, 1, 0):
        curve = mfg.monitor_signal(mfg.admittance_update(bc, eta[layer + 1], k0 * q[layer + 1] * d), eta[0], eta[-1], quantity)
        np.testing.assert_allclose(mfg.monitoring_curve(S.lossy, layer, d, m), curve, atol=precision.tol(3e-6, 1e-12))
        bc = mfg.admittance_update(bc, eta[layer + 1], k0 * q[layer + 1] * S.lossy.thickness[layer])


def test_partial_stack_and_witness_chip(precision):
    p = mfg.partial_stack(S.mirror, 6, 30e-9)
    np.testing.assert_allclose(p.thickness, [0] * 6 + [30e-9, L, H], rtol=1e-6)
    chip = mfg.partial_stack(S.mirror, 4, 30e-9, n_deposited=1)
    np.testing.assert_allclose(chip.thickness, [0] * 4 + [30e-9, L, 0, 0, 0], rtol=1e-6)
    m = mfg.MonitorConfig(WL0)
    whole = mfg.monitoring_curve(S.mirror, 0, jnp.array([H]), m)
    assert float(whole[0]) == pytest.approx(float(tmmax.spectrum(S.mirror, [WL0]).T[0, 0]), abs=precision.tol(1e-6, 1e-12))
    back = mfg.monitoring_curve(S.lossy, 0, jnp.array([120e-9]), mfg.MonitorConfig(WL0, side="back", quantity="R"))
    turned = tmmax.make_stack([1.52, 2.3 + 0.01j, 0.1 + 3.5j, 1.45, 1.0], [70e-9, 15e-9, 120e-9])
    assert float(back[0]) == pytest.approx(float(tmmax.spectrum(turned, [WL0]).R[0, 0]), abs=precision.tol(1e-6, 1e-12))
    air = mfg.with_ambient(tmmax.make_stack([1.33, 2.0, 1.5], [1e-7]))
    assert float(tmmax.materials.nk(air.materials[int(air.layout[0])], 5e-7).real) == 1
    with pytest.raises(ValueError, match="quantity"):
        mfg.monitoring_curve(S.mirror, 0, jnp.array([H]), mfg.MonitorConfig(WL0, quantity="A"))


def test_chart_and_turning_points(x64):
    m = mfg.MonitorConfig(WL0, quantity="R")
    chart = mfg.monitoring_chart(S.mirror, m, points_per_layer=101)
    assert chart.signal.shape == (9 * 101,) and int(chart.layer[0]) == 8 and int(chart.layer[-1]) == 0
    assert float(chart.d_cum[-1]) == pytest.approx(float(S.mirror.thickness.sum()))
    s = np.asarray(chart.signal).reshape(9, 101)
    for i, row in enumerate(s):  # every quarter wave ends at an extremum: maxima after high, minima after low index
        assert (row.argmax() if i % 2 == 0 else row.argmin()) == 100
    # closed form against a dense scan, on a layer that does not start on a real admittance
    stack = S.mirror.with_thickness(S.mirror.thickness.at[8].multiply(0.7))
    eta, q, k0 = mfg.monitoring.growth_state(stack, m)
    bc = mfg.admittance_update(jnp.stack([jnp.ones_like(eta[-1]), eta[-1]]), eta[9], k0 * q[9] * stack.thickness[8])
    grid = jnp.linspace(0, 400e-9, 4001)
    curve = mfg.monitoring_curve(stack, 7, grid, m)
    for order in (1, 2, 3):
        place, _ = mfg.find_extremum(grid, curve, order=order)
        exact = mfg.turning_point_thickness(bc[1] / bc[0], eta[8], q[8], WL0, order)
        assert float(place) == pytest.approx(float(exact), abs=1e-12)
    level = float(curve[600])
    assert float(mfg.level_crossing(grid, curve, level)) == pytest.approx(float(grid[600]), abs=2e-10)
    assert np.isnan(mfg.level_crossing(grid, curve, 2.0)) and np.isnan(mfg.find_extremum(grid, grid)[0])


# ---- runs ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("strategy", "wavelength"), [("turning_point", WL0), ("level", 520e-9)])
def test_a_perfect_run_gives_the_design(precision, strategy, wavelength):
    plan = mfg.MonitorPlan(wavelength, strategy=strategy)
    out = mfg.simulate_monochromatic_run(S.mirror, plan, mfg.RunConditions(), jax.random.key(0))
    np.testing.assert_allclose(out.thickness, S.mirror.thickness, rtol=precision.tol(3e-3, 2e-4))
    assert mfg.check_plan(S.mirror, plan) == []


def test_check_plan():
    assert len(mfg.check_plan(S.mirror, mfg.MonitorPlan(450e-9))) > 3 and "level" in mfg.check_plan(S.mirror, mfg.MonitorPlan(450e-9))[0]
    assert "flat" in mfg.check_plan(S.mirror, mfg.MonitorPlan(WL0, strategy="level"))[0]
    with pytest.raises(ValueError, match="strategy"):
        mfg.check_plan(S.mirror, mfg.MonitorPlan(WL0, strategy=("level",)))


def test_overshoot_of_a_turning_point(x64):
    """Near the top ``S = S0 + S'' x^2 / 2``: the stop comes ``sqrt(2 dS / S'')`` late."""
    one = tmmax.make_stack([1.0, 2.3, 1.52], [H])
    for dS in (1e-4, 4e-4):
        out = mfg.simulate_monochromatic_run(one, mfg.MonitorPlan(WL0, threshold=dS), mfg.RunConditions(), jax.random.key(0))
        curve = lambda d: mfg.monitoring_curve(one, 0, d[None], mfg.MonitorConfig(WL0))[0]
        bend = float(jax.grad(jax.grad(lambda u: curve(jnp.asarray(H) * u)))(1.0))
        assert float(out.thickness[0]) / H - 1 == pytest.approx(np.sqrt(2 * dS / abs(bend)), rel=0.02)


def test_errors_compensate_in_a_filter(x64):
    """Turning-point monitoring of a filter at its own wavelength keeps the peak although every layer is several percent off."""
    late = 0.06 / (np.pi / 2) * np.asarray(S.cavity.thickness).mean()
    conditions = mfg.RunConditions(overshoot_sigma=late, folded=True)
    runs = mfg.simulate_runs(S.cavity, mfg.MonitorPlan(WL0), conditions, jax.random.key(1), n_runs=100)
    wl = np.linspace(0.94, 1.06, 401) * WL0
    cavity = S.cavity
    peak = lambda d: mfg.feature_wavelength_map(tmmax.spectrum(cavity.with_thickness(d), wl).T[0], wl) / WL0
    out = mfg.self_compensation_ratio(runs, S.cavity, peak, jax.random.key(2))
    assert float(out.ratio) < 0.2
    a = mfg.simulate_monochromatic_run(S.cavity, mfg.MonitorPlan(WL0), conditions, jax.random.fold_in(jax.random.key(1), 7))
    np.testing.assert_allclose(runs.thickness[7], a.thickness, rtol=1e-9)


def test_noise_index_errors_and_chips(x64):
    plan = mfg.MonitorPlan(520e-9, strategy="level")
    base = mfg.simulate_monochromatic_run(S.mirror, plan, mfg.RunConditions(), jax.random.key(3)).thickness
    noisy = mfg.simulate_runs(S.mirror, plan, mfg.RunConditions(signal_noise=1e-3), jax.random.key(3), n_runs=200).thickness
    slope = jax.grad(lambda d: mfg.monitoring_curve(S.mirror, 8, d[None], mfg.MonitorConfig(520e-9))[0])(jnp.asarray(H))
    assert float(noisy[:, 8].std()) == pytest.approx(1e-3 / abs(float(slope)), rel=0.2)
    slots = len(S.mirror.materials)
    dn = jnp.zeros(slots).at[S.mirror.layout[1]].set(0.02)
    tp = mfg.simulate_monochromatic_run(S.mirror, mfg.MonitorPlan(WL0), mfg.RunConditions(index_dn=dn), jax.random.key(0))
    np.testing.assert_allclose(tp.thickness[0::2], H / 1.02, rtol=2e-3)  # a turning point sees the optical thickness
    chips = mfg.MonitorPlan(520e-9, strategy="level", chip_start=(4,))
    out = mfg.simulate_monochromatic_run(S.mirror, chips, mfg.RunConditions(), jax.random.key(0))
    np.testing.assert_allclose(out.thickness, base, rtol=5e-3)
    control = mfg.MonitoredControl(plan, mfg.RunConditions(signal_noise=1e-3))
    part = mfg.simulate_deposition(S.mirror, mfg.Process(control), jax.random.key(0), xy_grid=mfg.part_grid(0.1, 2))
    assert part.log.shape == (9,) and part.thickness_maps.shape == (9, 2, 2)


@pytest.mark.parametrize("criterion", ["discrepancy", "estimate"])
def test_broadband_run(x64, criterion):
    plan = xmfg.BroadbandPlan(np.linspace(420e-9, 900e-9, 80), criterion=criterion)
    out = xmfg.simulate_broadband_run(S.mirror, plan, mfg.RunConditions(), jax.random.key(0))
    np.testing.assert_allclose(out.thickness, S.mirror.thickness, rtol=2e-3)
    runs = xmfg.simulate_broadband_runs(S.mirror, plan, mfg.RunConditions(signal_noise=1e-3), jax.random.key(0), n_runs=8)
    spread = np.std(np.asarray(runs.thickness / S.mirror.thickness), axis=0)
    assert (spread > 0).all() and spread.max() < 0.02
    one = xmfg.simulate_broadband_run(S.mirror, plan, mfg.RunConditions(signal_noise=1e-3), jax.random.fold_in(jax.random.key(0), 3))
    np.testing.assert_allclose(runs.thickness[3], one.thickness, rtol=1e-9)
    with pytest.raises(ValueError, match="criterion"):
        xmfg.simulate_broadband_run(S.mirror, xmfg.BroadbandPlan(np.linspace(4e-7, 9e-7, 5), criterion="x"), mfg.RunConditions(), jax.random.key(0))


def test_thickness_estimate_reaches_the_cramer_rao_bound(x64):
    wl, sigma = np.linspace(420e-9, 900e-9, 60), 1e-3
    s = tmmax.make_stack([1.0, 2.3, 1.52], [250e-9])
    model = lambda d: tmmax.spectrum(s.with_thickness(d[None]), wl).T[0]
    d0 = jnp.asarray(250e-9)
    value, slope = jax.jvp(model, (d0,), (jnp.ones_like(d0),))
    noise = sigma * jax.random.normal(jax.random.key(0), (2000, 60))
    found = jax.vmap(lambda e: xmfg.thickness_estimate(value + e, model, d0, jnp.ones(60)))(noise)
    assert float(found.std()) == pytest.approx(sigma / float(jnp.sqrt(jnp.sum(slope**2))), rel=0.06)


# ---- environment -----------------------------------------------------------------------------------------------------


def props(stack, a, nu=0.2):
    n = len(stack.materials)
    return mfg.ThermalFilmProps(np.full(n, a), np.full(n, nu))


def test_thermal_strain(x64):
    p = props(S.cavity, 5e-6)
    np.testing.assert_allclose(mfg.thermal_strain_z(p, S.cavity.layout[1:-1], 5e-6, 100.0), 5e-4)
    stiff = mfg.thermal_strain_z(p, S.cavity.layout[1:-1], 9e-6, 100.0)
    np.testing.assert_allclose(stiff, (5e-6 + 0.5 * (5e-6 - 9e-6)) * 100)
    same = mfg.thermal_stack(S.cavity, p, alpha_substrate=9e-6, delta_T=0.0)
    np.testing.assert_array_equal(same.thickness, S.cavity.thickness)


def test_filter_drift(x64):
    hi, lo = (ThermoOptic(base=constant(n), dn_dT=b) for n, b in ((2.3, 3e-5), (1.45, 1e-5)))
    s = tmmax.make_stack([1.0, *[hi, lo] * 3, hi, hi, *[lo, hi] * 3, 1.52], S.cavity.thickness)
    drift = []
    for a_s in (3e-6, 9e-6, 15e-6):
        f = lambda wl, T: tmmax.spectrum(  # noqa: B023
            mfg.thermal_stack(s, props(s, 2e-6), alpha_substrate=a_s, delta_T=T - 293.15, temperature_K=T), wl[None]
        ).T[0, 0]
        wl = np.linspace(590e-9, 610e-9, 2001)
        top = lambda T: float(mfg.feature_wavelength_map(jax.vmap(lambda w: f(w, T))(jnp.asarray(wl)), wl))  # noqa: B023
        value = float(mfg.center_wavelength_shift(f, top(293.15), 293.15))
        assert value == pytest.approx((top(303.15) - top(283.15)) / 20, rel=1e-2)
        drift.append(value)
    assert drift[0] > drift[1] > drift[2]
    np.testing.assert_allclose(drift[0] - drift[1], drift[1] - drift[2], rtol=1e-2)
    edge = mfg.center_wavelength_shift(lambda w, T: w * 1e6 - 0.5 * T, 1e-6, 2.0, feature="edge")
    assert float(edge) == pytest.approx(0.5e-6)


def test_moisture(x64):
    for model in ("linear", "bruggeman"):
        film = lambda f, model=model: mfg.PorousFilm(constant(2.0), 0.95, f, model=model)
        n = [float(tmmax.materials.nk(film(f), 5e-7).real) for f in (0.0, 0.5, 1.0)]
        assert n[0] < n[1] < n[2] and (n[2] - n[0]) / n[0] == pytest.approx(0.0085, rel=0.25)
    solid = mfg.PorousFilm(constant(2.0), 1.0, 0.7)
    assert float(tmmax.materials.nk(solid, 5e-7).real) == 2
    s = tmmax.make_stack([1.0, mfg.PorousFilm(constant(2.0), 0.9), 1.52], [3e-7])
    vacuum, air = mfg.vacuum_to_air(s)
    assert float(vacuum.materials[1].fill_fraction) == 0 and float(air.materials[1].fill_fraction) == 1
    wet = mfg.apply_environment(s, mfg.EnvState(delta_T=50.0, fill_fraction=0.5), props=props(s, 1e-5), alpha_substrate=1e-5)
    assert float(wet.thickness[0]) == pytest.approx(3e-7 * (1 + 5e-4)) and float(wet.materials[1].fill_fraction) == 0.5
    assert float(mfg.aging_fill(1e9, 0.8, 1.0)) == pytest.approx(0.8)
    assert np.isfinite(jax.grad(lambda f: tmmax.spectrum(mfg.fill_state(s, f), [5e-7]).R.sum())(0.3))
