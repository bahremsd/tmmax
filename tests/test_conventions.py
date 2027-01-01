"""One test per numbered statement of docs/source/user_guide/conventions.rst. The docstring repeats the statement."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tests.oracle.smatrix_np import rt_coherent
from tmmax.angle import EPSILON, is_propagating_wave_s_pol
from tmmax.core import coherent_point, normal_q
from tmmax.core.coherent import cross_term
from tmmax.data import interpolate_nk
from tmmax.tmm import tmm

WL = 600e-9


def point(n, d, xi=0.0, pol="s", wl=WL, **kw):
    return coherent_point(jnp.asarray(n, complex), jnp.asarray(d, float), wl, xi, polarization=pol, **kw)


def test_C01_units_are_metres_and_radians(x64):
    """Lengths are in metres, angles in radians; only the ratio of thickness and wavelength matters."""
    quarter = float(tmmax.spectrum(tmmax.make_stack([1.0, 1.38, 1.9], [WL / 4 / 1.38]), [WL]).R[0, 0])
    assert quarter == pytest.approx(((1.9 - 1.38**2) / (1.9 + 1.38**2)) ** 2, abs=1e-14)
    a = tmmax.spectrum(tmmax.make_stack([1.0, 2.0, 1.5], [200e-9]), [WL], [np.pi / 4]).R
    b = tmmax.spectrum(tmmax.make_stack([1.0, 2.0, 1.5], [200.0], unit_hints=False), [600.0], [np.deg2rad(45)]).R
    np.testing.assert_allclose(a, b, rtol=1e-12)
    table = np.load(tmmax.data.__file__.replace("data.py", "nk_data/numpy/SiO2.npy"))
    wl_um = table[0][5]
    assert complex(interpolate_nk("SiO2")(wl_um * 1e-6)).real == pytest.approx(table[1][5], rel=1e-6)


@pytest.mark.parametrize(("double", "name"), [(False, "float32"), (True, "float64")])
def test_C02_shape_and_dtype(double, name):
    """Results have the shape (n_angles, n_wavelengths) and the default type of JAX."""
    with jax.enable_x64(double):
        R, T = tmm(["Air", "SiO2", "TiO2", "SiO2"], [100e-9, 50e-9], np.linspace(500e-9, 600e-9, 4), np.array([0.0, 0.3, 0.6]))
        s = tmmax.spectrum(tmmax.make_stack([1.0, 2.0, 1.5], [1e-7]), np.linspace(5e-7, 6e-7, 4), np.array([0.0, 0.3, 0.6]))
        assert R.shape == T.shape == s.R.shape == s.r.shape == (3, 4)
        assert str(R.dtype) == str(s.R.dtype) == name and s.r.dtype == jnp.result_type(name, 1j)


def test_C03_list_lengths():
    """N layers have N + 2 media from the side of the light to the exit side; layers are counted from 0."""
    s = tmmax.make_stack([1.0, 1.38, 2.3, 1.52], [10e-9, 20e-9])
    assert s.n_layers == 2 and len(s.layout) == 4
    assert [float(s.materials[i].n) for i in np.asarray(s.layout)] == pytest.approx([1.0, 1.38, 2.3, 1.52])
    with pytest.raises(ValueError):
        tmmax.make_stack([1.0, 1.38, 2.3, 1.52], [10e-9])


def test_C04_time_factor_and_loss(x64):
    """Fields go as exp(i (k z - w t)); k > 0 is loss; the phase of t grows with the thickness."""
    thin, thick = (complex(point([1.5, 1.5, 1.5], [d]).t) for d in (100e-9, 110e-9))
    assert np.angle(thick / thin) == pytest.approx(2 * np.pi / WL * 1.5 * 10e-9, abs=1e-12)
    lossy, gain = point([1.0, 2.0 + 0.1j, 1.0], [WL]), point([1.0, 2.0 - 0.1j, 1.0], [WL])
    assert float(lossy.R + lossy.T) < 1 < float(gain.R + gain.T)


def test_C05_sign_of_r_p(x64):
    """r_p = -r_s and t_p = t_s at normal incidence; r_p changes its sign at Brewster's angle."""
    n, d = [1.0, 2.2 + 0.1j, 0.2 + 3j, 1.5], [70e-9, 12e-9]
    s, p = point(n, d), point(n, d, pol="p")
    assert complex(p.r) == pytest.approx(-complex(s.r), abs=1e-14) and complex(p.t) == pytest.approx(complex(s.t), abs=1e-14)
    brewster = np.sin(np.arctan(1.5))
    below, above = (float(point([1.0, 1.5], [], x, "p").r.real) for x in (brewster - 0.01, brewster + 0.01))
    assert below > 0 > above and abs(complex(point([1.0, 1.5], [], brewster, "p").r)) < 1e-15


def test_C06_phase_references(x64):
    """r refers to the first interface, t runs from the first to the last interface."""
    n, d = 1.5, 300e-9
    matched = point([n, n, n], [d])
    assert abs(complex(matched.r)) < 1e-15 and complex(matched.t) == pytest.approx(np.exp(2j * np.pi * n * d / WL), abs=1e-13)
    film = complex(point([1.0, 2.0, 1.5], [d]).r)
    moved = complex(point([1.0, 1.0, 2.0, 1.5], [50e-9, d]).r)
    assert moved == pytest.approx(film * np.exp(4j * np.pi * 50e-9 / WL), abs=1e-13)


def test_C07_branch_of_the_normal_wavevector(x64):
    """xi is the same in all media; q has a positive imaginary part, or a positive real part if it is real."""
    nk = jnp.array([1.5, 1.0, 0.1 + 4j, 2.0, 1.0]) + 0j
    q = np.asarray(normal_q(nk, 1.2))
    np.testing.assert_allclose(q**2, np.asarray(nk) ** 2 - 1.44, rtol=1e-13)
    assert (q.imag[[1, 2, 4]] > 0).all() and (q.real[[0, 3]] > 0).all() and np.abs(q.imag[[0, 3]]).max() == 0


def test_C08_continuity(x64):
    """No jump when a loss goes to zero or when the angle passes the critical angle."""
    for pol in "sp":
        clean = point([1.5, 1.0, 1.5], [200e-9], 1.2, pol)
        for k in (1e-9, 1e-15):
            assert complex(point([1.5, 1.0 + 1j * k, 1.5], [200e-9], 1.2, pol).r) == pytest.approx(complex(clean.r), abs=1e-7)
        below, above = (point([1.5, 1.0], [], x, pol) for x in (1 - 1e-12, 1 + 1e-12))
        assert complex(below.r) == pytest.approx(complex(above.r), abs=1e-5)


def test_C09_transmittance_into_an_absorbing_medium(x64):
    """T is the power right behind the last interface."""
    n = 0.3 + 3.0j
    for xi in (0.0, 0.8):
        q0, q = np.sqrt(1 - xi**2), np.sqrt(n**2 - xi**2)
        ts, tp = 2 * q0 / (q0 + q), 2 * n * q0 / (n**2 * q0 + q)
        assert float(point([1.0, n], [], xi).T) == pytest.approx(abs(ts) ** 2 * q.real / q0, rel=1e-13)
        assert float(point([1.0, n], [], xi, "p").T) == pytest.approx(abs(tp) ** 2 * (n * np.conj(q / n)).real / q0, rel=1e-13)
        for pol in "sp":
            out = point([1.0, n], [], xi, pol)
            assert float(out.R + out.T) == pytest.approx(1, abs=1e-14)


def test_C10_incoherent_layers(x64):
    """An incoherent layer adds powers; 1 in coherency_list and incoherent=True mean the same."""
    plate = lambda d: float(tmmax.spectrum(tmmax.make_stack([1.0, 1.5, 1.0], [d], incoherent=[True]), [WL]).R[0, 0])
    R1 = (0.5 / 2.5) ** 2
    assert plate(1e-3) == pytest.approx(2 * R1 / (1 + R1), abs=1e-14) and plate(1.0001e-3) == pytest.approx(plate(1e-3), abs=1e-14)
    args = (["Air", "SiO2", "Air"], [5e-6], np.array([WL]), np.array([0.0]))
    thick, thin = tmm(*args, coherency_list=jnp.array([1])), tmm(*args, coherency_list=jnp.array([0]))
    new = tmmax.spectrum(tmmax.make_stack(["Air", "SiO2", "Air"], [5e-6], incoherent=[True]), [WL])
    assert float(thick[0][0, 0]) == pytest.approx(float(new.R[0, 0]), rel=1e-9) and abs(float(thin[0][0, 0]) - float(thick[0][0, 0])) > 1e-3


def test_C11_grid_and_paired_layout(x64):
    """Angles and wavelengths form a grid; paired=True combines them one by one."""
    s, wl, th = tmmax.make_stack([1.0, 2.0, 1.5], [1e-7]), np.linspace(5e-7, 7e-7, 3), np.array([0.0, 0.4, 0.8])
    grid, pairs = tmmax.spectrum(s, wl, th).R, tmmax.spectrum(s, wl, th, paired=True).R
    assert pairs.shape == (3,)
    np.testing.assert_allclose(pairs, np.diagonal(grid), rtol=1e-13)


def test_C12_tables_are_clamped(x64):
    """Outside its table a material keeps the value of the nearest end."""
    m = tmmax.materials.from_arrays([400e-9, 800e-9], [1.5, 1.7], [0.0, 0.1], unit="m")
    got = np.asarray(tmmax.materials.nk(m, jnp.array([100e-9, 600e-9, 2e-6])))
    np.testing.assert_allclose(got, [1.5, 1.6 + 0.05j, 1.7 + 0.1j], rtol=1e-12)


@pytest.mark.parametrize(("double", "tolerance"), [(False, 1e-5), (True, 1e-12)])
def test_C13_accuracy(double, tolerance):
    """Up to 10 layers: 1e-5 in single and 1e-12 in double precision."""
    rng = np.random.default_rng(0)
    with jax.enable_x64(double):
        for _ in range(10):
            n = np.concatenate([[1.0], rng.uniform(1.3, 4, 10) + 1j * rng.choice([0, 0.1], 10), [1.5]])
            d, theta = rng.uniform(10e-9, 200e-9, 10), rng.uniform(0, 1.4)
            for pol in "sp":
                R, T = (float(x[0, 0]) for x in rt_coherent(n[:, None], d, [WL], [theta], pol))
                out = tmmax.spectrum(tmmax.make_stack(list(n), d), [WL], [theta], polarization=pol)
                assert abs(float(out.R[0, 0]) - R) < tolerance and abs(float(out.T[0, 0]) - T) < tolerance


def test_C14_no_overflow():
    """Finite numbers for finite inputs, also for thick metals in single precision."""
    with jax.enable_x64(False):
        s = tmmax.make_stack([1.0, 0.2 + 5j, 2.0, 0.2 + 5j, 1.5], [1e-5, 1e-7, 1e-3])
        for pol in "sp":
            out = tmmax.spectrum(s, [WL], np.array([0.0, 1.0, np.pi / 2 - 1e-4]), polarization=pol)
            assert all(np.isfinite(x).all() for x in out if x is not None)
        g = jax.grad(lambda d: tmmax.spectrum(s.with_thickness(d), [WL]).R.sum())(s.thickness)
        assert np.isfinite(g).all()


def test_C15_absorptance(x64):
    """A = 1 - R - T; an absorbing incidence medium needs the cross term."""
    out = tmmax.spectrum(tmmax.make_stack([1.0, 2.0 + 0.3j, 1.5], [1e-7]), [WL], [0.5])
    assert float(out.A[0, 0]) == pytest.approx(1 - float(out.R[0, 0]) - float(out.T[0, 0]), abs=1e-15)
    n = jnp.array([1.5 + 0.2j, 2.5]) + 0j  # one interface absorbs nothing
    x = point(n, [])
    assert abs(float(1 - x.R - x.T)) > 1e-3
    assert float(1 - x.R - x.T + cross_term(x.r, n[0], n[0], "s")) == pytest.approx(0, abs=1e-14)


def test_C16_threshold_for_evanescent_waves():
    """The legacy rule calls |Im(N cos)| below 1000 eps zero; the new core uses a relative threshold."""
    assert 1000 * EPSILON == pytest.approx(2.2e-13, rel=0.01)
    with jax.enable_x64(True):
        n = jnp.array(-1.0 + 0.5e-13j)  # Im below the threshold: Re decides, so this is the backward wave
        assert not bool(is_propagating_wave_s_pol(n, jnp.array(0.0)))
        assert bool(is_propagating_wave_s_pol(jnp.array(-1.0 + 1e-10j), jnp.array(0.0)))
