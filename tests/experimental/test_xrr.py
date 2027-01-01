"""X-ray and neutron reflectivity (XRR-01, XRR-02)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.core import coherent
from tmmax.experimental import xrr
from tmmax.optim import Param

GOLD, SILICON = 1.23e-4 + 1.3e-5j, 2.0e-5 + 4.6e-7j


def parratt(q, sld, d, sigma):
    """Independent recursion, L. G. Parratt, Phys. Rev. 95, 359 (1954), with Nevot-Croce factors (time factor exp(+i w t), so the conjugate SLD)."""
    k = np.sqrt((np.asarray(q)[:, None] / 2) ** 2 - 4 * np.pi * (sld - sld[0]).conj() + 0j)
    k = np.where(k.imag < 0, -k, k)
    x = np.zeros(len(q), complex)
    for j in range(len(sld) - 2, -1, -1):
        r = (k[:, j] - k[:, j + 1]) / (k[:, j] + k[:, j + 1]) * np.exp(-2 * k[:, j] * k[:, j + 1] * sigma[j] ** 2)
        x = (r + x) / (1 + r * x)
        if j:
            x = x * np.exp(2j * k[:, j] * d[j - 1])
    return x


def random_sample(rng, n):
    sld = np.concatenate([[0], rng.uniform(1e-6, 1.5e-4, n + 1) + 1j * rng.uniform(0, 1e-5, n + 1)])
    return sld, rng.uniform(10, 300, n), rng.uniform(0, 6, n + 1)


@pytest.mark.parametrize("n", [0, 1, 5, 50])
def test_against_parratt(x64, n):
    sld, d, sigma = random_sample(np.random.default_rng(n), n)
    q = np.linspace(1e-3, 0.8, 200)
    np.testing.assert_allclose(xrr.reflectivity_amplitude(q, sld, d, sigma), parratt(q, sld, d, sigma), rtol=1e-9, atol=1e-14)


def test_limits(x64):
    sld = np.array([0, 2e-5])
    qc = float(xrr.critical_q(2e-5))
    assert qc == pytest.approx(0.0317, abs=1e-4)
    np.testing.assert_allclose(xrr.reflectivity(np.linspace(1e-3, 0.99 * qc, 20), sld, []), 1, atol=1e-12)
    q = np.array([100.0, 200.0]) * qc
    np.testing.assert_allclose(xrr.reflectivity(q, sld, []) * (2 * q / qc) ** 4, 1, rtol=1e-3)
    sld, d, sigma = random_sample(np.random.default_rng(1), 3)
    q = np.linspace(0.01, 0.5, 50)
    R, s = xrr.reflectivity(q, sld, d, sigma), 1.7
    np.testing.assert_allclose(xrr.reflectivity(s * q, s * s * sld, d / s, sigma / s), R, rtol=1e-10)
    np.testing.assert_allclose(xrr.reflectivity(q, np.full(4, sld[0]), [10.0, 20.0]), 0, atol=1e-30)
    same = xrr.reflectivity(q, np.insert(sld, 2, sld[1]), np.insert(d, 1, 0.0), None)
    np.testing.assert_allclose(same, xrr.reflectivity(q, sld, d, None), rtol=1e-10)
    thick = xrr.reflectivity(q, np.array([0, GOLD, SILICON]), [1e6])
    np.testing.assert_allclose(thick, xrr.reflectivity(q, np.array([0, GOLD]), []), rtol=1e-10)


def test_fringes_of_a_gold_film(x64):
    q = np.linspace(0.1, 0.6, 5001)
    R = np.asarray(xrr.reflectivity(q, np.array([0, GOLD, SILICON]), [200.0])) * q**4
    dips = q[1:-1][(R[1:-1] < R[:-2]) & (R[1:-1] < R[2:])]
    inside = np.sqrt(dips**2 - 16 * np.pi * GOLD.real)  # momentum transfer in the gold
    np.testing.assert_allclose(np.diff(inside), 2 * np.pi / 200, rtol=0.02)


def test_against_the_optical_solver(x64):
    wl = 1.5406
    sld, d = np.array([0, GOLD, SILICON]), np.array([200.0])
    q = np.linspace(0.02, 0.4, 40)
    n = np.sqrt(1 - 4 * np.pi * sld.conj() / (2 * np.pi / wl) ** 2 + 0j)
    alpha = np.asarray(xrr.angle_from_q(q, wl))
    out = coherent(jnp.asarray(n)[None], jnp.asarray(d), jnp.array([wl]), jnp.cos(alpha)[:, None], q0=jnp.sin(alpha)[:, None] + 0j, polarization="s")
    np.testing.assert_allclose(out.R[:, 0], xrr.reflectivity(q, sld, d), rtol=1e-6)
    np.testing.assert_allclose(xrr.q_from_angle(alpha, wl), q)
    delta, beta = xrr.delta_beta_from_sld(GOLD, wl)
    assert complex(xrr.sld_from_delta_beta(delta, beta, wl)) == pytest.approx(GOLD)


def test_gradients(x64):
    q = jnp.linspace(0.02, 0.4, 30)

    def f(p):
        return jnp.sum(jnp.log(xrr.reflectivity(q, jnp.stack([0j, p[0] + 1j * p[1], SILICON + 0j]), p[2:3], p[3:5])))

    p = jnp.array([1.23e-4, 1.3e-5, 200.0, 4.0, 3.0])
    g = jax.grad(f)(p)
    for i in range(5):
        h = 1e-5 * p[i]
        assert float(g[i]) == pytest.approx(float(f(p.at[i].add(h)) - f(p.at[i].add(-h))) / (2 * float(h)), rel=1e-6)
    assert np.isfinite(jax.grad(f)(p.at[3:].set(0.0))).all()


def test_resolution(x64):
    line = lambda p, q: p * q**2 + 1
    q = jnp.linspace(0.1, 0.5, 5)
    np.testing.assert_allclose(xrr.smear_gaussian(line, 2.0, q, 0.01, width="sigma"), 2 * (q**2 + 1e-4) + 1, rtol=1e-12)
    bell = lambda p, q: jnp.exp(-(q**2) / (2 * p**2))
    s, w = 0.2, 0.03
    exact = s / np.hypot(s, w) * np.exp(-(q**2) / (2 * (s * s + w * w)))
    np.testing.assert_allclose(xrr.smear_gaussian(bell, s, q, w, width="sigma"), exact, rtol=1e-10)
    np.testing.assert_allclose(
        xrr.smear_gaussian(bell, s, q, 0.1, relative=True, width="fwhm", n_points=25),
        s / np.hypot(s, 0.1 * q / 2.3548) * np.exp(-(q**2) / (2 * (s * s + (0.1 * q / 2.3548) ** 2))),
        rtol=1e-5,
    )
    curve = lambda d, q: xrr.reflectivity(q, jnp.array([0, GOLD, SILICON]), d)
    at = np.linspace(0.05, 0.3, 7)
    x = np.linspace(-6, 6, 4001)
    weight = np.exp(-x * x / 2) / np.trapezoid(np.exp(-x * x / 2), x)
    brute = [np.trapezoid(weight * np.asarray(curve(jnp.array([200.0]), jnp.asarray(a + 0.004 * x))), x) for a in at]
    np.testing.assert_allclose(xrr.smear_gaussian(curve, jnp.array([200.0]), at, 0.004, width="sigma", n_points=31), brute, rtol=1e-6)
    with pytest.raises(ValueError, match="width"):
        xrr.smear_gaussian(line, 1.0, q, 0.1, width="hwhm")


def test_footprint(x64):
    a = jnp.array([1e-3, 5e-3, 0.05])
    f = xrr.footprint_factor(a, sample_length=20.0, beam_width=0.1)
    np.testing.assert_allclose(f, np.minimum(1, 20 * np.sin(a) / 0.1))
    x = np.linspace(-1, 1, 200001) * 10
    for alpha in (1e-3, 4e-3):
        beam = np.exp(-4 * np.log(2) * (x * np.sin(alpha) / 0.1) ** 2)
        whole = 0.1 / np.sin(alpha) * np.sqrt(np.pi / (4 * np.log(2)))
        g = xrr.footprint_factor(alpha, sample_length=20.0, beam_width=0.1, profile="gauss")
        assert float(g) == pytest.approx(np.trapezoid(beam, x) / whole, rel=1e-6)
    np.testing.assert_allclose(
        xrr.correct_footprint(xrr.apply_footprint(a, a, sample_length=5.0, beam_width=1.0), a, sample_length=5.0, beam_width=1.0), a
    )
    with pytest.raises(ValueError, match="profile"):
        xrr.footprint_factor(a, sample_length=1.0, beam_width=1.0, profile="x")


def test_composition():
    n = xrr.number_density(2.33, 28.0855)
    assert float(n) == pytest.approx(0.04996, rel=1e-3)
    assert float(xrr.neutron_sld(n, 4.1491).real) == pytest.approx(2.07e-6, rel=5e-3)  # silicon
    assert float(xrr.xray_sld(n, 14.2, 0.33).real) == pytest.approx(2.0e-5, rel=0.02)


def test_file_reader(tmp_path):
    path = tmp_path / "r.txt"
    path.write_text("# a scan\nQ (1/nm), R, dR, dQ\n0.2, 0.5, 0.01, 0.002\n0.1, 1.0, 0.02, 0.001\n")
    d = xrr.read_reflectivity(path, q_unit="1/nm")
    np.testing.assert_allclose(d.q, [0.01, 0.02])
    np.testing.assert_allclose([d.y, d.sigma, d.dq], [[1, 0.5], [0.02, 0.01], [1e-4, 2e-4]])
    path.write_text("0.1 1.0\n0.2 0.5\n")
    assert xrr.read_reflectivity(path).dq is None
    path.write_text("nothing\n")
    with pytest.raises(ValueError, match="columns"):
        xrr.read_reflectivity(path)


def test_fit(x64):
    m = xrr.XrrModel(
        np.array([0, 1.23e-4, 2e-5]),
        np.array([0, 1.3e-5, 4.6e-7]),
        np.array([203.0]),
        np.array([5.0, 3.0]),
        scale=0.97,
        background=2e-7,
        relative=True,
    )
    q = np.linspace(0.02, 0.45, 150)
    clean = np.asarray(xrr.simulate(m, q, 0.03))
    rng = np.random.default_rng(0)
    data = xrr.XrrData(q, clean * (1 + 0.02 * rng.normal(size=150)), 0.02 * clean, np.full(150, 0.03))
    import dataclasses

    start = dataclasses.replace(m, thickness=np.array([196.0]), roughness=np.array([3.0, 3.0]), scale=1.0)
    free = {
        "thickness": Param(lower=150.0, upper=250.0, scale=10.0),
        "roughness": Param(lower=0.0, upper=15.0, scale=1.0),
        "scale": Param(lower=0.5, upper=1.5),
    }
    out, cov = xrr.fit_xrr(start, data, free, max_steps=60)
    assert float(out.params["thickness"][0]) == pytest.approx(203.0, abs=0.2)
    np.testing.assert_allclose(out.params["roughness"], [5.0, 3.0], atol=0.3)
    assert float(out.params["scale"]) == pytest.approx(0.97, abs=0.02)
    with pytest.raises(ValueError, match="unknown"):
        xrr.fit_xrr(start, data, {"colour": Param()})


def test_checks():
    text = " ".join(xrr.check_xrr_stack([0.0, 0.1], [0, 20.0 - 1j], [20.0], [15.0, 0.0]))
    for word in ("positive", "1e-6", "amplifies", "half the layer"):
        assert word in text
