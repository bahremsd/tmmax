"""Analytic and cross-code self-tests for the float64 NumPy oracle.

Expected values come from closed forms (Fresnel, Airy) or from the independent
Byrnes ``tmm`` 0.2.0 package in float64, never from the oracle's own output.
The oracle must never import JAX; that is checked in a subprocess.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from oracle.smatrix_np import rt_oracle

DEG = math.pi / 180.0
LAM = 550e-9
TOL = 1e-12
ATOL = 1e-30

tmm = pytest.importorskip("tmm")


def _byrnes(nk, d, wl, theta, pol):
    """Byrnes ``coh_tmm`` over the (angle, wavelength) grid, float64."""
    nk = np.asarray(nk, dtype=np.complex128)
    d = np.asarray(d, dtype=np.float64)
    wl = np.asarray(wl, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    R = np.zeros((theta.size, wl.size))
    T = np.zeros_like(R)
    d_list = [np.inf, *d.tolist(), np.inf]
    for j, lam in enumerate(wl):
        n_list = list(nk[:, j])
        for i, ang in enumerate(theta):
            result = tmm.coh_tmm(pol, n_list, d_list, float(ang), float(lam))
            R[i, j] = result["R"]
            T[i, j] = result["T"]
    return R, T


def _close(actual, expected, *, rtol=TOL, atol=ATOL):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def _i0(x):
    return np.asarray(x, dtype=np.complex128)


def _single_interface_RT(n0, n1, theta, pol):
    """Closed-form Fresnel power for one interface (independent of the oracle)."""
    n0 = _i0(n0)
    n1 = _i0(n1)
    theta = np.asarray(theta, dtype=np.complex128)
    sin1 = n0 * np.sin(theta) / n1
    cos0 = np.cos(theta)
    cos1 = np.sqrt(1.0 - sin1**2)
    cos1 = np.where((n1 * cos1).imag < 0.0, -cos1, cos1)
    if pol == "s":
        r = (n0 * cos0 - n1 * cos1) / (n0 * cos0 + n1 * cos1)
        t = 2.0 * n0 * cos0 / (n0 * cos0 + n1 * cos1)
    else:
        r = (n1 * cos0 - n0 * cos1) / (n1 * cos0 + n0 * cos1)
        t = 2.0 * n0 * cos0 / (n1 * cos0 + n0 * cos1)
    ratio = (n1 * cos1).real / (n0 * cos0).real if pol == "s" else ((n1 * np.conj(cos1)).real / (n0 * np.conj(cos0)).real)
    return np.abs(r) ** 2, np.abs(t) ** 2 * ratio


@pytest.mark.parametrize("pol", ["s", "p"])
def test_single_interface_fresnel(pol):
    nk = np.array([[1.0], [2.3], [2.3]], dtype=np.complex128)
    d = np.array([100e-9])
    theta = np.array([0.0, 15.0, 35.0, 60.0, 85.0]) * DEG
    R, T = rt_oracle(nk, d, np.array([LAM]), theta, pol)
    R_ref, T_ref = _single_interface_RT(1.0, 2.3, theta, pol)
    _close(R[:, 0], R_ref)
    _close(T[:, 0], T_ref)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_lossless_energy(pol):
    # Mismatched incidence/exit indices and oblique angles: the p power factor
    # is only correct if T uses the right factor.
    nk = np.array([[1.0], [2.3], [1.5]], dtype=np.complex128)
    d = np.array([120e-9])
    theta = np.array([0.0, 30.0, 60.0, 80.0]) * DEG
    R, T = rt_oracle(nk, d, np.array([LAM]), theta, pol)
    assert np.all(R >= 0.0) and np.all(T >= 0.0)
    _close(R + T, np.ones_like(R), rtol=0.0, atol=1e-14)


def _random_stacks(seed=20261114, count=10):
    rng = np.random.default_rng(seed)
    exits = (1.0, 1.5, 3.9 + 0.02j, 0.18 + 3.4j)
    for trial in range(count):
        layers = int(rng.integers(1, 7))
        nk = [1.0]
        d = []
        for _ in range(layers):
            nk.append(complex(rng.uniform(1.2, 2.5), rng.uniform(0.0, 0.05)))
            d.append(float(rng.uniform(20e-9, 300e-9)))
        nk.append(exits[trial % len(exits)])
        yield (
            np.array(nk, dtype=np.complex128)[:, None],
            np.array(d),
            float(rng.uniform(0.0, 1.4)),
            "p" if trial % 2 else "s",
        )


@pytest.mark.parametrize("index", range(10))
def test_matches_live_tmm(index):
    nk, d, angle, pol = list(_random_stacks())[index]
    R, T = rt_oracle(nk, d, np.array([LAM]), np.array([angle]), pol)
    R_ref, T_ref = _byrnes(nk, d, np.array([LAM]), np.array([angle]), pol)
    _close(R, R_ref)
    _close(T, T_ref)


def _iface_power(n_i, q_i, n_f, q_f, pol):
    """Fresnel power R, T of one interface from physical q = n cos(theta)."""
    cos_i = q_i / n_i
    cos_f = q_f / n_f
    if pol == "s":
        r = (q_i - q_f) / (q_i + q_f)
        t = 2.0 * q_i / (q_i + q_f)
        ratio = q_f.real / q_i.real
    else:
        r = (n_f * cos_i - n_i * cos_f) / (n_f * cos_i + n_i * cos_f)
        t = 2.0 * q_i / (n_f * cos_i + n_i * cos_f)
        ratio = (n_f * np.conj(cos_f)).real / (n_i * np.conj(cos_i)).real
    return np.abs(r) ** 2, np.abs(t) ** 2 * ratio


def _incoherent_slab_closed(n0, n1, n2, d, lam, theta, pol):
    """Closed-form R, T of one incoherent slab (intensity sum, Katsidis)."""
    n0, n1, n2 = _i0(n0), _i0(n1), _i0(n2)
    theta = np.asarray(theta, dtype=np.complex128)
    xi = n0 * np.sin(theta)
    q0 = np.sqrt(n0**2 - xi**2)
    q0 = np.where(q0.imag < 0.0, -q0, q0)
    q1 = np.sqrt(n1**2 - xi**2)
    q1 = np.where(q1.imag < 0.0, -q1, q1)
    q2 = np.sqrt(n2**2 - xi**2)
    q2 = np.where(q2.imag < 0.0, -q2, q2)
    phi = 2.0 * np.pi * d * q1 / lam
    P = np.exp(-2.0 * phi.imag)
    R01, T01 = _iface_power(n0, q0, n1, q1, pol)
    R10, T10 = _iface_power(n1, q1, n0, q0, pol)
    R12, T12 = _iface_power(n1, q1, n2, q2, pol)
    den = 1.0 - R10 * R12 * P**2
    R = R01 + T01 * T10 * R12 * P**2 / den
    T = T01 * T12 * P / den
    return R.real, T.real


def test_incoherent_beer_lambert():
    n0, n1, n2 = 1.0, 1.5 + 0.00527j, 1.0
    d = 10e-6
    theta = np.array([0.0, 0.6])
    nk = np.array([[n0], [n1], [n2]], dtype=np.complex128)
    for pol in ("s", "p"):
        R, T = rt_oracle(nk, np.array([d]), np.array([LAM]), theta, pol, np.array([True]))
        R_ref, T_ref = _incoherent_slab_closed(n0, n1, n2, d, LAM, theta, pol)
        _close(R[:, 0], R_ref)
        _close(T[:, 0], T_ref)


def _byrnes_incoherent(nk, d, wl, theta, pol, incoherent):
    nk = np.asarray(nk, dtype=np.complex128)
    d = np.asarray(d, dtype=np.float64)
    wl = np.asarray(wl, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    coherency = ["i"] + ["i" if flag else "c" for flag in incoherent] + ["i"]
    R = np.zeros((theta.size, wl.size))
    T = np.zeros_like(R)
    d_list = [np.inf, *d.tolist(), np.inf]
    for j, lam in enumerate(wl):
        n_list = list(nk[:, j])
        for i, ang in enumerate(theta):
            result = tmm.inc_tmm(pol, n_list, d_list, coherency, float(ang), float(lam))
            R[i, j] = result["R"]
            T[i, j] = result["T"]
    return R, T


@pytest.mark.parametrize("index", range(5))
def test_matches_live_inc_tmm(index):
    rng = np.random.default_rng(20261114 + index)
    layers = int(rng.integers(1, 6))
    nk = [1.0]
    d = []
    flags = []
    for _ in range(layers):
        nk.append(complex(rng.uniform(1.2, 2.0), rng.uniform(0.0, 0.02)))
        d.append(float(rng.uniform(0.2e-6, 12e-6)))
        flags.append(bool(rng.integers(0, 2)))
    nk.append(1.5)
    nk = np.array(nk, dtype=np.complex128)[:, None]
    d = np.array(d)
    flags = np.array(flags)
    angle = np.array([float(rng.uniform(0.0, 1.0))])
    pol = "p" if index % 2 else "s"
    R, T = rt_oracle(nk, d, np.array([LAM]), angle, pol, flags)
    R_ref, T_ref = _byrnes_incoherent(nk, d, np.array([LAM]), angle, pol, flags)
    _close(R, R_ref)
    _close(T, T_ref)


@pytest.mark.parametrize("n0, n1, n2", [(1.0, 1.5, 2.25), (1.0, 1.38, 1.52)])
def test_quarter_wave_ar_formula(n0, n1, n2):
    d = LAM / (4.0 * n1)
    nk = np.array([[n0], [n1], [n2]], dtype=np.complex128)
    R, T = rt_oracle(nk, np.array([d]), np.array([LAM]), np.array([0.0]), "s")
    expected = ((n0 * n2 - n1**2) / (n0 * n2 + n1**2)) ** 2
    _close(R[0, 0], expected, atol=1e-14)
    _close(T[0, 0], 1.0 - expected, atol=1e-14)


def test_normal_incidence_rp_minus_rs():
    from oracle.smatrix_np import _fresnel, _q

    nk = np.array([[1.0], [2.3], [1.5]], dtype=np.complex128)
    xi = np.array([[0.0]])
    q = _q(nk**2, xi)
    r_s, _ = _fresnel(nk, q, "s")
    r_p, _ = _fresnel(nk, q, "p")
    np.testing.assert_allclose(r_p, -r_s, rtol=0.0, atol=1e-15)


def test_normal_incidence_s_p_power_equal():
    nk = np.array([[1.0], [2.3], [1.5]], dtype=np.complex128)
    d = np.array([120e-9])
    Rs, Ts = rt_oracle(nk, d, np.array([LAM]), np.array([0.0]), "s")
    Rp, Tp = rt_oracle(nk, d, np.array([LAM]), np.array([0.0]), "p")
    np.testing.assert_allclose(Rs, Rp, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(Ts, Tp, rtol=0.0, atol=1e-15)


def test_output_shape_and_dtype():
    nk = np.array([[1.0], [2.3], [1.5]], dtype=np.complex128)
    theta = np.array([0.0, 0.3, 0.6])
    wl = np.array([500e-9, 550e-9, 600e-9, 650e-9])
    R, T = rt_oracle(nk, np.array([120e-9]), wl, theta, "s")
    assert R.shape == (3, 4) and T.shape == (3, 4)
    assert R.dtype == np.float64 and T.dtype == np.float64


def test_evanescent_branch_tir():
    # Frustrated TIR: the gap decays as exp(-Im(phi)); a wrong sqrt branch
    # would make it grow and the transmittance explode.
    nk = np.array([[1.5], [1.0], [1.5]], dtype=np.complex128)
    d = np.array([0.5e-6])
    theta = np.array([60.0 * DEG])
    wl = np.array([LAM])
    for pol in ("s", "p"):
        R, T = rt_oracle(nk, d, wl, theta, pol)
        R_ref, T_ref = _byrnes(nk, d, wl, theta, pol)
        _close(R, R_ref)
        _close(T, T_ref)
        assert np.all(np.isfinite(T))
        assert np.all((T >= 0.0) & (T < 1e-3))
        assert np.all((R > 0.99) & (R <= 1.0 + 1e-12))


def test_no_jax_import():
    import subprocess
    import sys
    from pathlib import Path

    tests_dir = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; "
        f"sys.path.insert(0, {tests_dir!r}); "
        "import oracle.smatrix_np; "
        "assert 'jax' not in sys.modules, 'oracle imported jax'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd=tests_dir,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


@pytest.mark.parametrize("pol", ["s", "p"])
def test_ftir_signed_negative_zero(pol):
    # Lossless glass / air gap / glass above the critical angle. The gap and
    # exit nk carry a signed -0.0 imaginary part, so eps - xi^2 is negative
    # real with a -0.0 imaginary part and its principal sqrt has Im(q) < 0.
    # The physical branch must flip it; without the flip the evanescent phase
    # grows and a thick (40 um) gap overflows to NaN. The reference is tmm on
    # the same stack with +0.0 imaginary parts.
    nk_neg = np.array(
        [[complex(1.5, -0.0)], [complex(1.0, -0.0)], [complex(1.5, -0.0)]],
        dtype=np.complex128,
    )
    nk_pos = np.array([[1.5 + 0j], [1.0 + 0j], [1.5 + 0j]], dtype=np.complex128)
    d = np.array([40e-6])
    theta = np.array([50.0, 60.0, 75.0]) * DEG
    wl = np.array([LAM])
    R, T = rt_oracle(nk_neg, d, wl, theta, pol)
    R_ref, T_ref = _byrnes(nk_pos, d, wl, theta, pol)
    assert np.all(np.isfinite(R)) and np.all(np.isfinite(T))
    _close(R, R_ref)
    _close(T, T_ref)
    assert np.all((T >= 0.0) & (T < 1e-30)), T
