"""Outputs, liquid crystals, magneto-optics, incoherent plates and chiral media (ANI-05, 07, 08, 09, 10)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tests.oracle import berreman as oracle
from tmmax import ellipsometry
from tmmax.experimental import aniso
from tmmax.experimental.aniso import incoherent, magneto

WL = np.array([500e-9, 633e-9])


def film(seed=0, loss=0.05):
    rng = np.random.default_rng(seed)
    n = rng.uniform(1.4, 2.3, (2, 3)) + 1j * loss
    return jnp.stack([aniso.biaxial_eps(*x, euler=rng.uniform(0, 3, 3)) for x in n]), np.array([150e-9, 90e-9])


# ---- outputs ---------------------------------------------------------------------------------------------------------


def test_isotropic_outputs(x64):
    s = tmmax.make_stack([1.0, 2.0, 3.8 + 0.02j], [120e-9])
    ref = tmmax.spectrum(s, WL, np.array([1.0]), polarization="both")
    J = aniso.isotropic_jones(ref.s.r, ref.p.r)
    M = aniso.mueller_from_jones(J)
    np.testing.assert_allclose(M, ellipsometry.mueller(ref, normalized=False), atol=1e-14)
    assert float(aniso.offdiagonal_block_norm(M).max()) < 1e-15
    np.testing.assert_allclose(aniso.mueller_from_jones(aniso.swap_basis(J), basis="ps"), M)
    g, e = aniso.generalized_ellipsometry(J), ellipsometry.psi_delta(ref)
    np.testing.assert_allclose(g.psi_pp, e.psi)
    np.testing.assert_allclose(g.delta_pp, e.delta)
    np.testing.assert_allclose([g.psi_ps, g.psi_sp], 0)
    full = aniso.aniso_rt(aniso.isotropic_eps(np.array([2.0])), [120e-9], 1.0, 3.8 + 0.02j, WL, [1.0])
    np.testing.assert_allclose(aniso.mueller_rt(full), M, atol=1e-13)


def test_mueller_of_a_tilted_crystal(x64):
    eps, d = film(loss=0.0)
    out = aniso.aniso_rt(eps, d, 1.0, 1.5, WL, [0.0, 0.9])
    R, T = aniso.mueller_rt(out), aniso.mueller_rt(out, mode="transmission")
    np.testing.assert_allclose(R[..., 0, 0] + T[..., 0, 0], 1, atol=1e-12)
    np.testing.assert_allclose(R[..., 0, 0], out.R.sum((-1, -2)) / 2, atol=1e-13)
    assert float(aniso.offdiagonal_block_norm(R).min()) > 1e-4
    np.testing.assert_allclose(ellipsometry.depolarization_index(R), 1, atol=1e-12)
    half = aniso.mueller_rt(aniso.aniso_rt(eps, d, 1.0, 1.5, WL, [0.0], sample_azimuth=np.pi))
    np.testing.assert_allclose(half[0], R[0], atol=1e-12)
    np.testing.assert_allclose(aniso.mueller_rt(out, normalized=True)[..., 0, 0], 1)
    with pytest.raises(ValueError, match="mode"):
        aniso.mueller_rt(out, mode="x")


@pytest.mark.parametrize("direction", [1, -1])
def test_handedness(direction):
    """Follow the field in time and look at the source: the first column of U turns clockwise."""
    s, p = np.array([0, 1.0, 0]), np.array([direction, 0, 0.0])
    U = np.asarray(aniso.circular_basis_matrix())
    E = lambda t: np.real((U[0, 0] * s + U[1, 0] * p) * np.exp(-1j * t))
    turning = np.cross(E(0.0), E(0.1)) @ np.array([0, 0, direction])  # along k: counterclockwise for an observer who looks at the source
    assert turning < 0
    with pytest.raises(ValueError, match="handedness"):
        aniso.circular_basis_matrix(handedness="x")


def test_circular_basis():
    J = aniso.to_circular_basis(aniso.isotropic_jones(-0.9, 0.9))
    np.testing.assert_allclose(J, [[0, -0.9], [-0.9, 0]], atol=1e-7)
    np.testing.assert_allclose(aniso.circular_rt(aniso.isotropic_jones(0.5, 0.5)), [[0.25, 0], [0, 0.25]], atol=1e-7)
    assert float(aniso.circular_asymmetry(jnp.array([[0.5, 0.1], [0.1, 0.1]]))) == pytest.approx(0.5)


# ---- liquid crystals -------------------------------------------------------------------------------------------------


def test_cholesteric_band(x64):
    no, ne, pitch = 1.5, 1.7, 350e-9
    wl = np.array([470e-9, 560e-9, 700e-9])
    n = aniso.plan_cholesteric(20 * pitch, pitch, 32)
    assert n == 640
    for hand, i in (("right", 0), ("left", 1)):
        eps, d = aniso.cholesteric_slices(no, ne, pitch=pitch, thickness=20 * pitch, n_slices=n, handedness=hand)
        R = aniso.circular_rt(aniso.aniso_rt(eps, d, 1.6, 1.6, wl, [0.0]).r)[0]
        assert float(R[1, i, i]) > 0.99 and float(R[1, 1 - i].max()) < 0.02  # keeps the handedness of the helix
        assert float(R[0].max()) < 0.1 and float(R[2].max()) < 0.1
    assert [float(x) for x in aniso.cholesteric_band(no, ne, pitch)] == pytest.approx([525e-9, 595e-9])
    with pytest.raises(ValueError, match="handedness"):
        aniso.cholesteric_slices(no, ne, pitch=pitch, thickness=pitch, n_slices=4, handedness="up")


def rotating_frame(no, ne, pitch, thickness, wl):
    """Exact transfer matrix of a helix at normal incidence: in the frame of the director the medium is uniform (H. de Vries, 1951)."""
    from scipy.linalg import expm

    k0, a = 2 * np.pi / wl, 2 * np.pi / pitch
    # f = (E1, E2, H1, H2) along and across the director; dE/dz = i k0 (H x z) and rotation of the frame
    A = np.zeros((4, 4), complex)
    A[0, 1], A[1, 0], A[2, 3], A[3, 2] = a, -a, a, -a
    A[0, 3], A[1, 2], A[2, 1], A[3, 0] = 1j * k0, -1j * k0, -1j * k0 * no**2, 1j * k0 * ne**2
    M = expm(-A * thickness)
    c, s = np.cos(a * thickness), np.sin(a * thickness)
    turn = np.kron(np.eye(2), [[c, s], [-s, c]])
    return M @ turn  # (Ex, Ey, Hx, Hy) at the top from those at the bottom


def test_helix_against_the_exact_solution(x64):
    no, ne, pitch, L, wl = 1.5, 1.7, 400e-9, 3e-6, 560e-9
    M = rotating_frame(no, ne, pitch, L, wl)
    order = [0, 3, 1, 2]
    P = M[np.ix_(order, order)] * np.outer([1, 1, 1, -1], [1, 1, 1, -1])
    W = oracle.isotropic_waves(1.0, 0.0)
    G = np.linalg.solve(W, P @ W[:, :2])
    t = np.linalg.inv(G[:2])
    r = G[2:] @ t
    error = []
    for n in (400, 800):
        eps, d = aniso.cholesteric_slices(no, ne, pitch=pitch, thickness=L, n_slices=n)
        out = aniso.aniso_rt(eps, d, 1.0, 1.0, [wl], [0.0])
        error.append(max(np.abs(out.r[0, 0] - r).max(), np.abs(out.t[0, 0] - t).max()))
    assert error[1] < 2e-3 and error[0] / error[1] == pytest.approx(4, rel=0.1)


def test_twisted_nematic(x64):
    """Mauguin limit: a slow quarter turn guides the polarization by 90 degrees; the first Gooch-Tarry minimum blocks it."""
    kw = {"total_twist": np.pi / 2, "n_slices": 200}
    eps, d = aniso.twisted_nematic_slices(1.5, 1.6, thickness=50e-6, **kw)
    out = aniso.aniso_rt(eps, d, 1.55, 1.55, [550e-9], [0.0])
    assert float(out.T[0, 0, 0, 1]) > 0.98 and float(out.T[0, 0, 1, 1]) < 0.02  # p in (along x), s out
    first = np.sqrt(3) / 2 * 550e-9 / 0.1
    eps, d = aniso.twisted_nematic_slices(1.5, 1.6, thickness=first, **kw)
    assert float(aniso.aniso_rt(eps, d, 1.55, 1.55, [550e-9], [0.0]).T[0, 0, 1, 1]) < 2e-3
    np.testing.assert_allclose(aniso.director_vector(0.3, 0.2), [np.cos(0.2) * np.cos(0.3), np.cos(0.2) * np.sin(0.3), np.sin(0.2)], atol=1e-7)
    assert aniso.director_slices(np.full(3, 1.5), np.full(3, 1.6), np.zeros(5), 0.0, 1e-6)[0].shape == (3, 5, 3, 3)


# ---- magneto-optics --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("incident", ["s", "p"])
def test_polar_kerr_of_a_bulk_magnet(x64, incident):
    eps_d, Q = -13.0 + 20.0j, 0.03 + 0.01j
    rp, rm = ((1 - n) / (1 + n) for n in (np.sqrt(eps_d * (1 + Q)), np.sqrt(eps_d * (1 - Q))))  # E ~ (1, +i) and (1, -i)
    eps = aniso.magneto_optic_eps(eps_d, Q, aniso.magnetization_vector(0.0, 0.0))
    np.testing.assert_allclose(eps[0, 1], -1j * Q * eps_d)
    out = aniso.aniso_rt(eps[None], [5e-6], 1.0, 1.0, WL, [0.0])
    # laboratory frame: x in -> (r+ + r-)/2 along x and i (r+ - r-)/2 along y
    chi = 1j * (rp - rm) / (rp + rm)
    K = aniso.kerr_angles(out.r, incident=incident)
    exact = magneto.ellipse_angles(chi)
    np.testing.assert_allclose(K.rotation[0], exact.rotation, rtol=1e-9)
    np.testing.assert_allclose(K.ellipticity[0], exact.ellipticity, rtol=1e-9)
    small = aniso.kerr_angles(out.r, incident=incident, exact=False)
    assert complex(small.rotation[0, 0], small.ellipticity[0, 0]) == pytest.approx(chi, rel=1e-9)
    flipped = aniso.aniso_rt(aniso.magneto_optic_eps(eps_d, -Q, jnp.array([0, 0, 1.0]))[None], [5e-6], 1.0, 1.0, WL, [0.0])
    np.testing.assert_allclose(aniso.kerr_angles(flipped.r, incident=incident).rotation, -K.rotation, rtol=1e-9)


def test_faraday_slab(x64):
    eps_d, Q, d = 4.0, 0.01, 2e-6
    out = aniso.aniso_rt(aniso.magneto_optic_eps(eps_d, Q, jnp.array([0, 0, 1.0]))[None], [d], 1.0, 1.0, WL, [0.0])

    def slab(n):
        r, e = (1 - n) / (1 + n), np.exp(2j * np.pi * n * d / WL)
        return (1 - r * r) * e / (1 - r * r * e * e)

    a, b = slab(np.sqrt(eps_d * (1 + Q))), slab(np.sqrt(eps_d * (1 - Q)))
    exact = np.angle(a / b) / 2
    F = aniso.faraday_angles(out.t)
    np.testing.assert_allclose(np.abs(F.rotation[0]), np.abs(exact), rtol=1e-9)
    np.testing.assert_allclose(aniso.faraday_angles(out.t, incident="p").rotation, F.rotation, rtol=1e-9)
    assert np.asarray(out.R.sum(-2) + out.T.sum(-2)) == pytest.approx(1)
    # double pass through mirror: Faraday rotation adds up, natural activity cancels
    mirror = jnp.eye(3)[None] * (0.05 + 50j) ** 2
    twice = aniso.aniso_rt(jnp.concatenate([aniso.magneto_optic_eps(eps_d, Q, jnp.array([0, 0, 1.0]))[None], mirror]), [d, 1e-6], 2.0, 1.0, WL, [0.0])
    once = aniso.aniso_rt(aniso.magneto_optic_eps(eps_d, Q, jnp.array([0, 0, 1.0]))[None], [d], 2.0, 2.0, WL, [0.0])
    np.testing.assert_allclose(np.abs(aniso.kerr_angles(twice.r).rotation), 2 * np.abs(aniso.faraday_angles(once.t).rotation), rtol=2e-2)


def test_transverse_kerr(x64):
    def R(sign, angle):
        eps = aniso.magneto_optic_eps(-13.0 + 20.0j, sign * 0.03, aniso.magnetization_vector(np.pi / 2, np.pi / 2))
        return aniso.aniso_rt(eps[None], [1e-6], 1.0, 1.0, WL, [angle])

    a, b = R(1, 1.0), R(-1, 1.0)
    d = aniso.transverse_kerr(a.R[..., 1, 1], b.R[..., 1, 1])
    assert np.abs(d).min() > 1e-4 and np.abs(a.r[..., 0, 1]).max() < 1e-14
    np.testing.assert_allclose(aniso.transverse_kerr(b.R[..., 1, 1], a.R[..., 1, 1]), -d)
    np.testing.assert_allclose(aniso.transverse_kerr(R(1, 0.0).R[..., 1, 1], R(-1, 0.0).R[..., 1, 1]), 0, atol=1e-14)


# ---- thick crystals --------------------------------------------------------------------------------------------------


def test_coherency_conversion(x64):
    J = np.random.default_rng(0).normal(size=(2, 2, 2)) @ np.array([1, 1j])
    vacuum = incoherent.isotropic_halfspace(1.0, 0.3)
    for sign in (-1, 1):
        np.testing.assert_allclose(
            incoherent._mueller(incoherent._square(jnp.asarray(J)), vacuum, vacuum, sign), aniso.mueller_from_jones(J, s34_sign=sign), atol=1e-13
        )


def test_thick_isotropic_plate(x64):
    """Same answer as the incoherent solver of the library for a coated plate."""
    n = np.array([2.0, 1.5 + 1e-6j, 1.8])
    s = tmmax.make_stack([1.0, *n, 1.0], [100e-9, 1e-3, 60e-9], incoherent=[False, True, False])
    ref = tmmax.spectrum(s, WL, np.array([0.0, 0.8]), polarization="both")
    out = aniso.aniso_rt_incoherent(aniso.isotropic_eps(n), [100e-9, 1e-3, 60e-9], 1.0, 1.0, WL, [0.0, 0.8], incoherent_layers=(1,))
    np.testing.assert_allclose(out.M_R[..., 0, 0], (ref.s.R + ref.p.R) / 2, atol=1e-9)
    np.testing.assert_allclose(out.M_T[..., 0, 0], (ref.s.T + ref.p.T) / 2, atol=1e-9)
    np.testing.assert_allclose(out.M_T[..., 0, 1], (ref.p.T - ref.s.T) / 2, atol=1e-9)


def test_thick_crystal(x64):
    """Closed form, average over the thickness and a sum over the beams agree."""
    plate = aniso.uniaxial_eps(1.544, 1.553, theta=1.2, phi=0.5) + 0j
    coat = aniso.isotropic_eps(np.array([2.0]))
    eps, d = jnp.concatenate([coat, plate[None]]), [80e-9, 100e-6]
    kw = {"incoherent_layers": (1,)}
    a = aniso.aniso_rt_incoherent(eps, d, 1.0, 1.0, WL, [0.3], **kw)
    b = aniso.aniso_rt_incoherent(eps, d, 1.0, 1.0, WL, [0.3], method="thickness_average", n_avg=64, **kw)
    np.testing.assert_allclose(a.M_T[..., 0, 0] + a.M_R[..., 0, 0], 1, atol=1e-10)
    np.testing.assert_allclose(b.M_T[..., 0, 0] + b.M_R[..., 0, 0], 1, atol=1e-10)
    np.testing.assert_allclose(a.M_T, b.M_T, atol=5e-3)
    np.testing.assert_allclose(a.M_R, b.M_R, atol=5e-3)
    assert float(ellipsometry.depolarization_index(a.M_T).max()) < 1 - 1e-6
    two = aniso.aniso_rt_incoherent(
        jnp.stack([plate, plate]), [90e-6, 100e-6], 1.0, 1.0, WL[:1], [0.0], incoherent_layers=(0, 1), method="thickness_average"
    )
    assert float(two.M_R[0, 0, 0, 0] + two.M_T[0, 0, 0, 0]) == pytest.approx(1)
    with pytest.raises(ValueError, match="exactly one"):
        aniso.aniso_rt_incoherent(jnp.stack([plate, plate]), d, 1.0, 1.0, WL, [0.0], incoherent_layers=(0, 1))
    assert float(aniso.thickness_window(1.5, 600e-9)) == pytest.approx(200e-9)


# ---- chiral media ----------------------------------------------------------------------------------------------------


def test_bianisotropic_matrix(x64):
    rng = np.random.default_rng(0)
    c = lambda: rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    eps = c() + 4 * np.eye(3)
    np.testing.assert_allclose(aniso.delta_matrix_bianisotropic(eps, np.eye(3), 0 * eps, 0 * eps, 0.4), aniso.delta_matrix(eps, 0.4), atol=1e-14)
    for _ in range(3):
        eps, mu, a, b = c() + 4 * np.eye(3), 0.2 * c() + np.eye(3), 0.2 * c(), 0.2 * c()
        q, _ = oracle.maxwell_modes(np.block([[eps, a], [b, mu]]), 0.6)
        np.testing.assert_allclose(
            np.sort_complex(np.linalg.eigvals(aniso.delta_matrix(eps, 0.6, mu=mu, xi_me=a, zeta_me=b))), np.sort_complex(q), atol=1e-10
        )


@pytest.mark.parametrize("angle", [0.0, 0.5, 1.0])
def test_circular_waves(x64, angle):
    n0, kappa = 1.5, 0.05
    a, b = aniso.pasteur_tensors(kappa)
    xi = np.sin(angle)
    q = np.linalg.eigvals(aniso.delta_matrix(np.eye(3) * n0**2, xi, xi_me=a, zeta_me=b))
    up, down = aniso.circular_indices(n0, kappa)
    np.testing.assert_allclose(np.sort(q.real), np.sort([s * np.sqrt(n * n - xi * xi) for s in (1, -1) for n in (up, down)]), atol=1e-12)


def chiral(kappa, eps=2.25, d=20e-6, wl=WL, angle=0.0, n=1.0, extra=None, **kw):
    a, b = aniso.pasteur_tensors(np.array([kappa]))
    e = jnp.eye(3)[None] * eps
    thickness = [d]
    if extra is not None:
        e, thickness = jnp.concatenate([e + 0j, extra]), [d, 1e-6]
        a, b = (jnp.concatenate([x, jnp.zeros((1, 3, 3))]) for x in (a, b))
    return aniso.aniso_rt(e, thickness, n, n, wl, [angle], me=aniso.MagnetoElectric(xi_me=a, zeta_me=b), **kw)


def test_rotation_of_a_matched_slab(x64):
    """eps = mu = 1: nothing is reflected and linear light turns by 2 pi kappa d / wavelength."""
    kappa, d = 1e-3, 20e-6
    out = chiral(kappa, 1.0, d)
    np.testing.assert_allclose(out.R, 0, atol=1e-24)
    turn = 2 * np.pi * kappa * d / WL
    F = aniso.faraday_angles(out.t)
    np.testing.assert_allclose(np.abs(F.rotation[0]), turn, rtol=1e-9)
    np.testing.assert_allclose(aniso.faraday_angles(out.t, incident="p").rotation, F.rotation, rtol=1e-9)
    tc = aniso.to_circular_basis(out.t)[0]
    phase = np.exp(2j * np.pi * d / WL)
    np.testing.assert_allclose(tc[:, 1, 1], phase * np.exp(1j * turn), atol=1e-10)  # left-handed light has the index n0 + kappa
    np.testing.assert_allclose(tc[:, 0, 0], phase * np.exp(-1j * turn), atol=1e-10)
    np.testing.assert_allclose(tc[:, 0, 1], 0, atol=1e-12)


def test_chiral_slab(x64):
    n0, kappa, d = 1.5, 0.02, 3e-6
    out = chiral(kappa, n0**2, d)
    rf = (1 - n0) / (1 + n0)
    tc, rc = aniso.to_circular_basis(out.t)[0], aniso.to_circular_basis(out.r)[0]
    e = {h: np.exp(2j * np.pi * (n0 + h * kappa) * d / WL) for h in (1, -1)}
    for i, h in ((0, -1), (1, 1)):
        # an inner reflection swaps the handedness: one way with the index n0 + kappa, the way back with n0 - kappa
        np.testing.assert_allclose(np.abs(rc[:, i, i]), 0, atol=1e-12)
        np.testing.assert_allclose(tc[:, i, i], (1 - rf**2) * e[h] / (1 - rf**2 * e[1] * e[-1]), atol=1e-10)
    np.testing.assert_allclose(out.R.sum(-2) + out.T.sum(-2), 1, atol=1e-12)
    for angle in (0.0, 0.8):
        a, b = chiral(kappa, angle=angle), chiral(-kappa, angle=angle)
        for name in ("r", "t"):
            x, y = getattr(a, name), getattr(b, name)
            np.testing.assert_allclose(x[..., 0, 1], -y[..., 0, 1], atol=1e-12)
            np.testing.assert_allclose(x[..., 1, 1], y[..., 1, 1], atol=1e-12)
    np.testing.assert_allclose(chiral(kappa, method="transfer", d=3e-6).t, chiral(kappa, d=3e-6).t, atol=1e-11)


def test_natural_activity_cancels_on_the_way_back(x64):
    mirror = jnp.eye(3)[None] * (0.05 + 50j) ** 2
    out = chiral(0.01, 2.25, 5e-6, n=1.5, extra=mirror)
    np.testing.assert_allclose(aniso.kerr_angles(out.r).rotation, 0, atol=1e-10)
    assert np.abs(aniso.faraday_angles(chiral(0.01, 2.25, 5e-6, n=1.5).t).rotation).min() > 0.4


def test_chiral_gradient_and_checks(x64):
    f = lambda k: jnp.sum(
        aniso.aniso_rt(
            jnp.eye(3)[None] * 2.25,
            [2e-6],
            1.0,
            1.0,
            WL,
            [0.6],
            me=aniso.MagnetoElectric(xi_me=aniso.pasteur_tensors(k)[0][None], zeta_me=aniso.pasteur_tensors(k)[1][None]),
        ).R[..., 1, 0]
    )
    h = 1e-6
    assert float(jax.grad(f)(0.02)) == pytest.approx(float(f(0.02 + h) - f(0.02 - h)) / (2 * h), rel=1e-7)
    a, b = aniso.pasteur_tensors(0.1)
    eye = np.eye(3)
    assert aniso.check_bianisotropic(2.25 * eye, eye, a, b) == []
    words = " ".join(aniso.check_bianisotropic((2.25 - 0.1j) * eye, eye, a, a) + aniso.check_bianisotropic(eye, eye, 10 * a, 10 * b))
    for w in ("reciprocal", "Hermitian", "amplifies", "smaller than the index", "diverges"):
        assert w in words
    with pytest.raises(ValueError, match="general"):
        aniso.propagator(eye, 0.0, 1e-7, 1e7, kind="diagonal", mu=eye)
