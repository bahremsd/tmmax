"""Phase derivatives against closed forms, Byrnes with finite differences, and themselves (UF-01 to UF-05, UF-08, UF-09)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import tmmax
from tmmax import ultrafast as uf
from tmmax.materials import Sellmeier, make_tabulated, nk
from tmmax.optim import objective, required_outputs

SILICA = Sellmeier(b=[0.6961663, 0.4079426, 0.8974794], c_um2=[0.0684043**2, 0.1162414**2, 9.896161**2])
W0 = float(2 * np.pi * uf.C_M_PER_FS / 800e-9)
OMEGA = np.linspace(2.1, 2.6, 41)


def gti():
    return tmmax.make_stack([1.0, 2.3, 50j], [5e-6])


def quarter_wave(first, pairs=30, wl0=0.8e-6):
    hi, lo = 2.3, 1.45
    order = (hi, lo) if first == "H" else (lo, hi)
    return tmmax.make_stack([1.0, *order * pairs, 1.52], [wl0 / 4 / n for n in order * pairs])


def chirped(n_pairs=10):
    centre = np.linspace(700e-9, 900e-9, n_pairs)
    d = np.stack([centre / 4 / 2.3, centre / 4 / 1.45], 1).ravel()
    return tmmax.make_stack([1.0, *([2.3, SILICA] * n_pairs), 1.52], d)


def byrnes_phase(stack, omega, th, pol, quantity):
    """Unwrapped phase and its central differences from Byrnes coh_tmm (e^{-iwt}, same reference planes)."""
    h = 2e-4
    grid = np.arange(-6, 7) * h
    out = []
    for w in omega:
        values = []
        for x in w + grid:
            wl = 2 * np.pi * uf.C_M_PER_FS / x
            index = [complex(nk(stack.materials[i], jnp.asarray(wl))) for i in np.asarray(stack.layout)]
            values.append(tmm.coh_tmm(pol, index, [np.inf, *np.asarray(stack.thickness), np.inf], th, wl)[quantity])
        phase = np.unwrap(np.angle(values))
        out.append(np.polyfit(grid, phase, 5)[::-1][1:4] * [1, 2, 6])
    return np.array(out).T


def test_units(precision):
    np.testing.assert_allclose(uf.omega_to_wavelength(uf.wavelength_to_omega(800e-9)), 800e-9, rtol=precision.tol(1e-6, 1e-14))
    assert float(uf.wavelength_to_omega(800e-9)) == pytest.approx(2.35456, rel=1e-5)


def test_engine_on_known_phases(x64):
    b = (3.0, -20.0, 45.0, 700.0)

    def a(w, scale):
        x = w - W0
        phase = 0.3 + b[0] * x + b[1] * x**2 / 2 + b[2] * x**3 / 6 + b[3] * x**4 / 24
        return scale * (1 + w**2) * jnp.exp(1j * phase)

    d = uf.phase_derivatives(a, W0, 0.7j, order=4)
    np.testing.assert_allclose([d.gd, d.gdd, d.tod, d.fod], b, rtol=1e-11)
    low = uf.phase_derivatives(a, jnp.asarray([W0, W0]), 1.0, order=2)
    np.testing.assert_allclose(low.gdd, b[1], rtol=1e-11)
    assert low.tod is None and low.gd.shape == (2,)
    dark = uf.phase_derivatives(lambda w, k: 0j * w, W0, 1.0)
    assert np.isnan(dark.gd) and float(dark.power) == 0
    masked = jax.grad(lambda s: jnp.nansum(uf.phase_derivatives(a, jnp.asarray([W0]), s, order=1, min_power=1e3).gd))(1.0)
    assert np.isfinite(masked)
    with pytest.raises(ValueError):
        uf.phase_derivatives(a, W0, 1.0, order=5)


def test_gti_closed_form(precision):
    omega = np.linspace(2.0, 2.7, 101)
    t0 = 2 * 2.3 * 5e-6 / uf.C_M_PER_FS
    R = ((2.3 - 1) / (2.3 + 1)) ** 2
    beta = float(np.angle((2.3 - 50j) / (2.3 + 50j)))
    d = uf.dispersion(gti(), omegas=omega, orders=(1, 2), smoothness="off")
    gd, gdd = (np.asarray(f(omega, R=R, t0_fs=t0, phase_offset=beta)) for f in (uf.gti_group_delay, uf.gti_gdd))
    np.testing.assert_allclose(d.gd[0], gd, rtol=precision.tol(1e-3, 1e-10))
    np.testing.assert_allclose(d.gdd[0], gdd, atol=precision.tol(20.0, 1e-7))
    np.testing.assert_allclose(d.power, 1, atol=precision.tol(1e-5, 1e-12))


def test_quarter_wave_centre(precision):
    for first, probe in (("H", 1.56971), ("L", 5.23499)):
        wl0 = 0.8e-6
        w0 = float(uf.wavelength_to_omega(wl0))
        delta = 0.02
        d = uf.dispersion(quarter_wave(first), omegas=[w0 - delta, w0, w0 + delta], orders=(1, 2), smoothness="off")
        closed = float(uf.qw_center_delay(1.0, 2.3, 1.45, wl0, first=first))
        assert closed == pytest.approx(probe, rel=1e-5)
        assert float(d.gd[0, 1]) == pytest.approx(closed, rel=precision.tol(1e-3, 1e-8))
        assert abs(float(d.gdd[0, 1])) < precision.tol(5e-2, 1e-9)
        assert float(d.gd[0, 0]) == pytest.approx(float(d.gd[0, 2]), rel=precision.tol(1e-3, 1e-9))
        assert float(d.gdd[0, 0]) == pytest.approx(-float(d.gdd[0, 2]), rel=precision.tol(2e-2, 1e-7))


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("quantity", ["r", "t"])
def test_against_byrnes(x64, pol, quantity):
    s, omega = chirped(), np.array([2.2, 2.35, 2.5])
    d = uf.dispersion(s, omegas=omega, angles=[0.3], polarization=pol, quantity=quantity, smoothness="off")
    gd, gdd, tod = byrnes_phase(s, omega, 0.3, pol, quantity)
    np.testing.assert_allclose(d.gd[0], gd, rtol=1e-6)
    np.testing.assert_allclose(d.gdd[0], gdd, atol=1e-3 * np.abs(gdd).max())
    np.testing.assert_allclose(d.tod[0], tod, atol=3e-2 * np.abs(tod).max())
    out = tmmax.spectrum(s, uf.omega_to_wavelength(omega), [0.3], polarization=pol)
    np.testing.assert_allclose(d.power, getattr(out, quantity.upper()), atol=1e-12)


def test_reference_planes(x64):
    vacuum = tmmax.make_stack([1.0, 1.0, 1.0], [10e-6])
    t = uf.dispersion(vacuum, omegas=OMEGA, quantity="t", smoothness="off")
    np.testing.assert_allclose(t.gd, 33.35640951981521, rtol=1e-12)
    np.testing.assert_allclose(t.gdd, 0, atol=1e-9)
    s, th = chirped(), 0.4
    ahead = tmmax.make_stack([1.0, 1.0, *([2.3, SILICA] * 10), 1.52], [3e-6, *np.asarray(s.thickness)])
    a, b = (uf.dispersion(x, omegas=OMEGA, angles=[th], smoothness="off") for x in (s, ahead))
    np.testing.assert_allclose(b.gd - a.gd, 2 * 3e-6 * np.cos(th) / uf.C_M_PER_FS, rtol=1e-9)
    glass = uf.dispersion(tmmax.make_stack([1.0, 1.5], []), omegas=OMEGA, polarization="both", smoothness="off")
    np.testing.assert_allclose(np.abs(glass.s.phase), np.pi)
    np.testing.assert_allclose(glass.p.phase, 0, atol=1e-15)


def test_back_side(x64):
    s = chirped()
    flipped = tmmax.make_stack([1.52, *([SILICA, 2.3] * 10), 1.0], np.asarray(s.thickness)[::-1])
    for quantity in "rt":
        a = uf.dispersion(s, omegas=OMEGA, angles=[0.2], side="back", quantity=quantity, smoothness="off")
        b = uf.dispersion(flipped, omegas=OMEGA, angles=[0.2], quantity=quantity, smoothness="off")
        np.testing.assert_allclose(a.gdd, b.gdd, atol=1e-7 * np.abs(b.gdd).max())
        np.testing.assert_allclose(a.power, b.power, atol=1e-12)


def test_api_rules(x64):
    s = chirped()
    d = uf.dispersion(s, [900e-9, 800e-9], angles=[0.0, 0.1, 0.2], polarization="both", orders=(2,), smoothness="off")
    assert d.s.gdd.shape == (3, 2) and d.p.tod is None and d.s.omega[0] < d.s.omega[1]
    named = tmmax.make_stack(["Air", "TiO2", "SiO2"], [100e-9])
    with pytest.warns(UserWarning, match="linear"):
        uf.dispersion(named, [800e-9])
    with pytest.raises(ValueError, match="linear"):
        uf.dispersion(named, [800e-9], smoothness="error")
    assert uf.check_dispersion(s, [800e-9]) == ()
    with pytest.raises(TypeError, match="tabulate"):
        uf.dispersion(tmmax.tabulate(s, [800e-9]), [800e-9])
    with pytest.raises(ValueError, match="incoherent"):
        uf.dispersion(tmmax.make_stack([1.0, 1.5, 1.0], [1e-3], incoherent=[True]), [800e-9])
    with pytest.raises(ValueError, match="average"):
        uf.dispersion(s, [800e-9], polarization="u")
    with pytest.raises(ValueError, match="absorbs"):
        uf.dispersion(tmmax.make_stack([1.5 + 0.1j, 1.0], []), [800e-9], angles=[0.3])
    with pytest.raises(ValueError, match="exactly one"):
        uf.dispersion(s)
    assert len(uf.precision_advice(1e-3, order=3, max_gdd_fs2=2e3, dtype="float32")) == 3
    assert uf.precision_advice(1e-3, order=3, dtype="float64") == ()


def test_transforms_and_gradient(x64):
    s, w = chirped(4), jnp.asarray([2.3, 2.4])
    uf.dispersion_at.clear_cache()
    uf.dispersion_at(s, w)
    uf.dispersion_at(s.with_thickness(1.01 * s.thickness), w)
    assert uf.dispersion_at._cache_size() == 1
    batch = jax.vmap(lambda d: uf.dispersion_at(s.with_thickness(d), w).gdd)(jnp.stack([s.thickness, 1.01 * s.thickness]))
    np.testing.assert_allclose(batch[0], uf.dispersion_at(s, w).gdd, rtol=1e-9)
    f = lambda d: jnp.sum(uf.dispersion_at(s.with_thickness(d * 1e-9), w, angles=jnp.asarray([0.2]), polarization="p", orders=(2,)).gdd ** 2)  # noqa: E731
    d0 = s.thickness * 1e9
    g = jax.grad(f)(d0)
    for j in (0, 3, 7):
        h = 1e-3
        numeric = (f(d0.at[j].add(h)) - f(d0.at[j].add(-h))) / (2 * h)
        assert float(g[j]) == pytest.approx(float(numeric), rel=1e-5)


@pytest.mark.parametrize("orders", [(1,), (1, 2, 3), (1, 2, 3, 4)])
def test_taylor_equals_nested(precision, orders):
    for s in (chirped(5), tmmax.make_stack([1.0, 1.5], []), tmmax.make_stack([1.0, 2.0 + 0.1j, 1.5, 0.2 + 3j], [0.0, 1e-7])):
        for pol, side, quantity in (("s", "front", "r"), ("p", "back", "t"), ("p", "front", "r")):
            kw = {"angles": jnp.asarray([0.0, 0.5]), "polarization": pol, "side": side, "quantity": quantity, "orders": orders}
            if side == "back" and s.materials[-1].k != 0:
                continue
            a, b = (uf.dispersion_at(s, jnp.asarray([2.3, 2.4]), method=m, **kw) for m in ("nested", "taylor"))
            for name in ("phase", "gd", "gdd", "tod", "fod"):
                x, y = getattr(a, name), getattr(b, name)
                if x is not None:
                    np.testing.assert_allclose(np.asarray(y), np.asarray(x), atol=precision.tol(2e-2, 1e-9) * (1 + np.abs(x).max()), err_msg=name)


def test_bulk(x64):
    wl = np.array([800e-9, 1030e-9])
    m = uf.material_dispersion(SILICA, wl)
    np.testing.assert_allclose(m.gvd_fs2_per_mm, uf.sellmeier_gvd(wl, np.asarray(SILICA.b), np.asarray(SILICA.c_um2)), rtol=1e-9)
    assert float(m.gvd_fs2_per_mm[0]) == pytest.approx(36.16, abs=0.05)  # Malitson 1965 fused silica at 800 nm
    assert float(m.tod_fs3_per_mm[0]) == pytest.approx(27.5, abs=0.3)
    slope = (nk(SILICA, 800.001e-9).real - nk(SILICA, 799.999e-9).real) / 2e-12
    assert float(m.n_group[0]) == pytest.approx(float(m.n[0] - 800e-9 * slope), rel=1e-7)
    grid = np.arange(700e-9, 1100e-9, 10e-9)
    n = np.asarray(nk(SILICA, grid)).real
    linear = tmmax.Tabulated(jnp.asarray(grid), jnp.asarray(n), jnp.zeros(grid.size))
    k2 = uf.material_dispersion(linear, [803e-9])  # inside one interval n is a straight line in wavelength
    expected = 0.0  # n'' = 0, so beta'' = 0
    assert float(k2.gvd_fs2_per_mm[0]) == pytest.approx(expected, abs=1e-9)
    cubic = uf.material_dispersion(make_tabulated(grid, n, np.zeros(grid.size), interp="cubic"), [803e-9])
    assert float(cubic.gvd_fs2_per_mm[0]) == pytest.approx(float(uf.sellmeier_gvd(803e-9, np.asarray(SILICA.b), np.asarray(SILICA.c_um2))), rel=2e-2)


def test_plate_and_system(x64):
    w = jnp.asarray([W0, 2.4])
    one = uf.plate_phase(SILICA, 1e-3, w)
    np.testing.assert_allclose(one.gdd, uf.material_dispersion(SILICA, uf.omega_to_wavelength(w)).gvd_fs2_per_mm, rtol=1e-10)
    slope = jax.grad(lambda length: uf.plate_phase(SILICA, length, w).gdd[0])(1e-3)
    assert float(slope) == pytest.approx(float(one.gdd[0]) / 1e-3, rel=1e-10)
    two = uf.combine(one, one)
    np.testing.assert_allclose(uf.bounces(one, 2).gdd, two.gdd, rtol=1e-14)
    mirror = uf.dispersion_at(chirped(), w, angles=jnp.asarray([0.1, 0.1]))
    total = uf.combine(one, uf.bounces(mirror, 3))
    assert total.gdd.shape == (2, 2) and total.omega is mirror.omega
    np.testing.assert_allclose(uf.angle_average(mirror).gdd[0], mirror.gdd[0], rtol=1e-12)
    with pytest.raises(ValueError, match="frequency"):
        uf.check_same_grid(mirror, uf.dispersion_at(chirped(), w * 1.01))
    x = uf.plate_phase(SILICA, 20e-6, w, angle_of_incidence=0.5)
    slab = tmmax.make_stack([SILICA, SILICA, SILICA], [20e-6])
    n0 = nk(SILICA, uf.omega_to_wavelength(w)).real
    oblique = uf.dispersion_at(slab, w, xi=jnp.asarray([jnp.sin(0.5)]), quantity="t")
    np.testing.assert_allclose(oblique.gdd[0], x.gdd, rtol=1e-7)
    assert n0.shape == (2,)


def test_coated_plate_against_full_stack(x64):
    """Average over one fringe period of the coherent stack equals the composed main pulse for weak echoes."""
    length, w0 = 20e-6, W0
    ar = 800e-9 / 4 / 1.2
    full = tmmax.make_stack([1.0, 1.2, SILICA, 1.2, 1.0], [ar, length, ar])
    ng = float(uf.material_dispersion(SILICA, [800e-9]).n_group[0])
    period = np.pi * uf.C_M_PER_FS / (ng * length)
    grid = jnp.asarray(w0 + period * (np.arange(64) / 64 - 0.5))
    d = uf.dispersion_at(full, grid, quantity="t", orders=(1, 2))
    front = uf.dispersion_at(tmmax.make_stack([1.0, 1.2, SILICA], [ar]), grid, quantity="t", orders=(1, 2))
    back = uf.dispersion_at(tmmax.make_stack([SILICA, 1.2, 1.0], [ar]), grid, quantity="t", orders=(1, 2))
    whole = uf.coated_plate_transmission(front, uf.plate_phase(SILICA, length, grid), back)
    assert float(jnp.mean(d.gd)) == pytest.approx(float(jnp.mean(whole.gd)), rel=1e-4)


def test_merit(x64):
    rng = np.random.default_rng(0)
    gd, target, w = rng.normal(size=(2, 30)), rng.normal(size=30), rng.uniform(size=30)
    best = uf.gd_error(gd, target, weights=w)
    shift = np.sum(w * (gd - target), -1, keepdims=True) / w.sum()
    assert float(best) == pytest.approx(float(uf.gd_error(gd - shift, target, weights=w, free_offset=False)), rel=1e-12)
    assert float(uf.gd_error(gd + 7, target, weights=w)) == pytest.approx(float(best), rel=1e-12)
    assert float(best) <= float(uf.gd_error(gd, target, weights=w, free_offset=False))
    omega = np.linspace(2, 3, 40)
    phase = 50 * (omega - 2.4) ** 2
    assert float(uf.phase_error(np.angle(np.exp(1j * (phase + 0.4 + 3 * omega))), phase, omega)) < 1e-20
    x = np.linspace(0, 4 * np.pi, 400)
    assert float(uf.gdd_ripple(5 * np.sin(x), tolerance=1.0, beta=20.0)) ** 0.5 == pytest.approx(10, abs=2 * np.log(400) / 20)
    band = uf.band_weights(np.linspace(1, 2, 5), 1.2, 1.8)
    np.testing.assert_array_equal(band, [0, 1, 1, 1, 0])
    bad = jnp.asarray([jnp.nan, 1.0, 1.0, 1.0, 9.0])
    assert float(uf.gdd_error(bad, 1.0, tolerance=1.0, weights=band)) == 0
    assert np.isfinite(jax.grad(lambda v: uf.gdd_error(v, 0.0, tolerance=1.0, weights=band))(bad)).all()
    assert float(uf.reflectance_floor(jnp.asarray([0.9999]), 0.99, tolerance=1e-3)) < 1e-9
    assert float(uf.reflectance_error(jnp.asarray([0.98]), 0.99, tolerance=0.01)) == pytest.approx(1)


def test_merit_of_a_mirror(x64):
    s, w = chirped(6), jnp.linspace(2.2, 2.5, 7)

    def merit(d):
        obs = uf.dispersion_at(s.with_thickness(d * 1e-9), w, polarization="both", orders=(2,))
        terms = [
            uf.dispersive_mirror_term(r_min=0.99, r_tol=0.01, gdd_target=-50.0, gdd_tol=20.0),
            uf.gdd_term(-50.0, tolerance=10.0),
            uf.gd_term(0.0),
        ]
        assert required_outputs(terms) == {"rt"}
        return objective(terms, obs)

    d0 = s.thickness * 1e9
    g, h = jax.grad(merit)(d0), 1e-3
    numeric = (merit(d0.at[4].add(h)) - merit(d0.at[4].add(-h))) / (2 * h)
    assert float(g[4]) == pytest.approx(float(numeric), rel=1e-5)
    obs = uf.dispersion_at(s, w, polarization="both", orders=(2,))
    kw = {"r_min": 0.99, "r_tol": 0.01, "gdd_target": -50.0, "gdd_tol": 20.0}
    halves = [float(uf.dispersive_mirror_merit(x, **kw)) for x in obs]
    assert float(uf.dispersive_mirror_merit(obs, **kw)) == pytest.approx(np.mean(halves))


def test_goos_haenchen(precision):
    n1, n2, wl = 1.5, 1.0, 633e-9
    s = tmmax.make_stack([n1, n2], [])
    th = np.deg2rad([50.0, 60.0, 80.0])
    out = uf.angular_phase(s, [wl], th, polarization="both")
    closed = wl / n1 / np.pi * np.tan(th) / np.sqrt(np.sin(th) ** 2 - (n2 / n1) ** 2)
    np.testing.assert_allclose(out.s.shift[:, 0], closed, rtol=precision.tol(1e-3, 1e-10))
    phase_p = lambda x: -2 * np.arctan(n1**2 * np.sqrt(x**2 - n2**2) / (n2**2 * np.sqrt(n1**2 - x**2)))  # noqa: E731
    xi, h = n1 * np.sin(th), 1e-6
    slope = (phase_p(xi + h) - phase_p(xi - h)) / (2 * h)
    np.testing.assert_allclose(out.p.dphi_dxi[:, 0], slope, rtol=precision.tol(2e-3, 1e-6))
    below = uf.angular_phase(s, [wl], [0.3])
    assert abs(float(below.shift[0, 0])) < 1e-12 and bool(below.valid[0, 0])
    edge = uf.angular_phase(s, [wl], xi=[1.0002, 1.3])
    assert not bool(edge.valid[0, 0]) and bool(edge.valid[1, 0])
    shift = uf.lateral_shift(s, [wl], xi=[1.0002, 1.3])
    assert np.isnan(shift[0, 0]) and np.isfinite(shift[1, 0])


def test_angular_phase_of_a_plasmon_against_byrnes(x64):
    s, wl = tmmax.make_stack([1.515, 0.18 + 3.4j, 1.0], [50e-9]), 633e-9
    xi, h = 1.515 * np.sin(np.deg2rad(50)), 1e-5
    r = [tmm.coh_tmm("p", [1.515, 0.18 + 3.4j, 1.0], [np.inf, 50e-9, np.inf], np.arcsin(x / 1.515), wl)["r"] for x in (xi - h, xi + h)]
    numeric = np.angle(r[1] / r[0]) / (2 * h)
    out = uf.angular_phase(s, [wl], xi=[xi], polarization="p")
    assert float(out.dphi_dxi[0, 0]) == pytest.approx(numeric, rel=1e-5)
    g = jax.grad(lambda d: uf.angular_phase(s.with_thickness(d[None]), [wl], xi=[xi], polarization="p").shift.sum())(jnp.asarray(50e-9))
    assert np.isfinite(g)
