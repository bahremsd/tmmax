"""4x4 solver against an independent Maxwell oracle, closed forms and the isotropic core (ANI-01, 02, 03, 04, 06)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tests.oracle import berreman as oracle
from tmmax.core import coherent
from tmmax.experimental import aniso
from tmmax.experimental.aniso import halfspace
from tmmax.materials import constant, nk

WL = np.array([500e-9, 633e-9])
XI = np.array([0.0, 0.4, 0.8])


def crystal(rng, *, loss=0.0):
    n = rng.uniform(1.3, 2.5, 3) + 1j * loss * rng.uniform(0, 1, 3)
    return np.asarray(aniso.biaxial_eps(*n, euler=rng.uniform(0, 3, 3)))


def random_stack(seed, n=4, loss=0.0):
    rng = np.random.default_rng(seed)
    return np.array([crystal(rng, loss=loss) for _ in range(n)]), rng.uniform(20e-9, 400e-9, n)


# ---- tensors and materials -------------------------------------------------------------------------------------------


def test_tensors(x64):
    t, p = np.deg2rad(45), np.deg2rad(30)
    a = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    np.testing.assert_allclose(aniso.uniaxial_eps(1.5, 1.7, theta=t, phi=p), 2.25 * np.eye(3) + (1.7**2 - 2.25) * np.outer(a, a), rtol=1e-14)
    np.testing.assert_allclose(aniso.uniaxial_eps(1.5, 1.5, theta=0.3, phi=2.0), 2.25 * np.eye(3), atol=1e-15)
    R = np.asarray(aniso.rotation_matrix(0.3, 1.1, -0.7))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(
        aniso.rotate_eps(aniso.diagonal_eps(1.0, 2.0, 3.0), aniso.rotation_matrix(np.pi / 2, 0.0, 0.0)), np.diag([4, 1, 9]), atol=1e-14
    )
    e = np.asarray(aniso.biaxial_eps(1.4 + 0.1j, 1.6, 1.9, euler=np.array([0.3, 1.1, -0.7])))
    np.testing.assert_allclose(e, e.T, atol=1e-15)
    assert np.trace(e) == pytest.approx((1.4 + 0.1j) ** 2 + 1.6**2 + 1.9**2)
    np.testing.assert_allclose(
        aniso.biaxial_eps(1.5, 1.5, 1.7, euler=np.array([p + np.pi / 2, t, 0.0])), aniso.uniaxial_eps(1.5, 1.7, theta=t, phi=p), atol=1e-14
    )


def test_materials(x64):
    o, e = constant(1.5), constant(1.7, 0.01)
    axis = lambda name: aniso.Uniaxial(no=o, ne=e, optic_axis=name, theta=0.4, phi=0.2)
    np.testing.assert_allclose(aniso.nk_tensor(axis("z"), WL)[0], np.diag([2.25, 2.25, (1.7 + 0.01j) ** 2]), rtol=1e-14)
    np.testing.assert_allclose(aniso.nk_tensor(axis("x"), WL)[1], np.diag([(1.7 + 0.01j) ** 2, 2.25, 2.25]), rtol=1e-14)
    np.testing.assert_allclose(aniso.nk_tensor(axis("tilted"), WL)[0], aniso.uniaxial_eps(1.5, 1.7 + 0.01j, theta=0.4, phi=0.2), rtol=1e-14)
    b = aniso.Biaxial(nx=o, ny=e, nz=constant(1.6))
    turned = aniso.Biaxial(nx=o, ny=e, nz=constant(1.6), euler=np.array([0.1, 0.2, 0.3]))
    assert [aniso.is_diagonal(m) for m in (o, axis("z"), axis("tilted"), b, turned)] == [True, True, False, True, False]
    leaves, tree = jax.tree.flatten(axis("x"))
    assert jax.tree.unflatten(tree, leaves).optic_axis == "x" and len(leaves) == 6
    media = (constant(1.0), axis("z"), turned)
    assert aniso.resolve_tensors(media, [0, 1, 2, 1], WL).shape == (2, 4, 3, 3)
    assert aniso.resolve_principal(media[:2], [0, 1, 0], WL).shape == (2, 3, 3)
    with pytest.raises(ValueError, match="tilted"):
        aniso.resolve_principal(media, [0, 1], WL)
    with pytest.raises(TypeError, match="anisotropic"):
        nk(axis("z"), WL)
    aniso.validate_aniso(turned, WL)
    for bad, word in (
        (axis("w"), "optic_axis"),
        (aniso.Uniaxial(no=1.5, ne=e), "isotropic material"),
        (aniso.Biaxial(nx=o, ny=o, nz=o, euler=np.zeros(2)), "3 angles"),
    ):
        with pytest.raises(ValueError, match=word):
            aniso.validate_aniso(bad)


# ---- isotropic and diagonal limits -----------------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["smatrix", "transfer"])
def test_isotropic_limit(x64, method):
    n, d = np.array([1.0, 2.1 + 0.02j, 1.4, 0.2 + 3.0j, 1.52]), np.array([120e-9, 80e-9, 15e-9])
    eps = aniso.isotropic_eps(n[1:-1])
    out = aniso.aniso_rt(eps, d, n[0], n[-1], WL, xi=XI, method=method)
    ref = coherent(jnp.broadcast_to(n, (2, 5)), jnp.asarray(d), jnp.asarray(WL), jnp.broadcast_to(XI[:, None], (3, 2)), polarization="both")
    for i, x in enumerate((ref.s, ref.p)):
        for name in ("r", "t", "R", "T"):
            np.testing.assert_allclose(getattr(out, name)[..., i, i], getattr(x, name), atol=1e-13)
    np.testing.assert_allclose(out.r[..., 0, 1], 0, atol=1e-15)
    angles = aniso.aniso_rt(eps, d, n[0], n[-1], WL, np.arcsin(XI), method=method)
    np.testing.assert_allclose(angles.r, out.r, atol=1e-13)


def test_principal_axes(x64):
    rng = np.random.default_rng(3)
    film = rng.uniform(1.3, 2.4, (3, 3)) + 1j * rng.uniform(0, 0.1, (3, 3))
    nk3 = np.concatenate([np.full((1, 3), 1.0), film, np.full((1, 3), 1.5)])
    d = rng.uniform(30e-9, 300e-9, 3)
    two = aniso.rt_diagonal(np.broadcast_to(nk3, (2, 5, 3)), d, WL, xi=XI, polarization="both")
    eps = aniso.diagonal_eps(*film.T)
    four = aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI)
    for i, x in enumerate((two.s, two.p)):
        for name in ("r", "t", "R", "T"):
            np.testing.assert_allclose(getattr(four, name)[..., i, i], getattr(x, name), atol=1e-12)
    np.testing.assert_allclose(four.r[..., 1, 0], 0, atol=1e-14)
    quarter = aniso.rt_diagonal(np.broadcast_to(nk3, (2, 5, 3)), d, WL, xi=XI, polarization="p", azimuth_quarter_turns=1)
    np.testing.assert_allclose(
        quarter.r, aniso.rt_diagonal(np.broadcast_to(nk3[:, [1, 0, 2]], (2, 5, 3)), d, WL, xi=XI, polarization="p").r, rtol=1e-13
    )
    np.testing.assert_allclose(quarter.r, aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI, sample_azimuth=np.pi / 2).r[..., 1, 1], atol=1e-12)
    fast = aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI, method="transfer", layer_kinds=("diagonal", "general", "diagonal"))
    np.testing.assert_allclose(fast.r, four.r, atol=1e-12)
    bad = np.broadcast_to(nk3, (2, 5, 3)).copy()
    bad[:, -1, 2] = 1.7
    assert "last medium" in aniso.check_principal_stack(bad)[0] and not aniso.check_principal_stack(np.broadcast_to(nk3, (2, 5, 3)))


def test_uniaxial_film_closed_form(x64):
    """Airy formula of one film with the axis along z: q_p = n_o sqrt(1 - xi^2 / n_e^2), admittance n_o^2 / q_p."""
    no, ne, d, wl, xi = 1.65, 1.49, 400e-9, 550e-9, 0.7
    q = np.array([np.sqrt(1 - xi**2), no * np.sqrt(1 - xi**2 / ne**2), np.sqrt(1.5**2 - xi**2)])
    Y = np.array([1, no**2, 1.5**2]) / q
    r1, r2 = (Y[1] - Y[0]) / (Y[1] + Y[0]), (Y[2] - Y[1]) / (Y[2] + Y[1])
    e = np.exp(4j * np.pi * q[1] * d / wl)
    out = aniso.rt_diagonal(np.array([[[1] * 3, [no, no, ne], [1.5] * 3]]), [d], [wl], xi=[xi], polarization="p")
    assert complex(out.r[0, 0]) == pytest.approx((r1 + r2 * e) / (1 + r1 * r2 * e), abs=1e-14)


def test_metal_multilayer_is_a_uniaxial_medium(x64):
    metal, glass, pairs, period = -9.0 + 0.5j, 2.25, 200, 1e-9
    wl, xi = np.array([1.5e-6]), np.array([0.5])
    stack = np.sqrt(np.array([1, *[metal, glass] * pairs, 2.25], complex))
    fine = coherent(jnp.asarray(stack)[None], jnp.full(2 * pairs, period / 2), jnp.asarray(wl), jnp.asarray(xi)[:, None], polarization="p")
    x, z = (metal + glass) / 2, 2 / (1 / metal + 1 / glass)
    n = np.sqrt(np.array([[[1, 1, 1], [x, x, z], [2.25] * 3]], complex))
    film = aniso.rt_diagonal(n, [pairs * period], wl, xi=xi, polarization="p")
    assert complex(film.r[0, 0]) == pytest.approx(complex(fine.r[0, 0]), abs=3e-3)


# ---- general stacks --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("loss", [0.0, 0.2])
def test_against_the_oracle(x64, seed, loss):
    eps, d = random_stack(seed, loss=loss)
    for method in ("smatrix", "transfer"):
        out = aniso.aniso_rt(eps, d, 1.0, 1.52, WL, xi=XI, method=method)
        for i, xi in enumerate(XI):
            for j, wl in enumerate(WL):
                r, t, power = oracle.solve(eps, d, 1.0, 1.52, wl, xi)
                np.testing.assert_allclose(out.r[i, j], r, atol=1e-10)
                np.testing.assert_allclose(out.t[i, j], t, atol=1e-10)
                np.testing.assert_allclose(out.T_total[i, j], power, atol=1e-10)
    if loss == 0:
        np.testing.assert_allclose(out.R.sum(-2) + out.T.sum(-2), 1, atol=1e-12)
    else:
        assert (np.asarray(out.R.sum(-2) + out.T.sum(-2)) < 1).all()


def test_reciprocity(x64):
    """Light sent back along the transmitted ray: t_ij(xi) of the stack equals the reversed one, turned by 180 degrees, up to the sign of p."""
    eps, d = random_stack(7)
    turned = np.asarray(aniso.rotate_eps(eps, aniso.rotation_matrix(np.pi, 0.0, 0.0)))
    flip = np.diag([1, 1, -1])
    back = flip @ turned[::-1] @ flip  # seen from the other side with x along the ray
    a = aniso.aniso_rt(eps, d, 1.0, 1.0, WL, xi=XI)
    b = aniso.aniso_rt(back, d[::-1], 1.0, 1.0, WL, xi=XI)
    np.testing.assert_allclose(a.T, np.swapaxes(b.T, -1, -2), atol=1e-12)
    # reflection: the reversed path has the opposite xi, which is the same as a half turn of the sample
    c = aniso.aniso_rt(eps, d, 1.0, 1.0, WL, xi=XI, sample_azimuth=np.pi)
    np.testing.assert_allclose(a.r[..., 0, 1], -c.r[..., 1, 0], atol=1e-12)
    np.testing.assert_allclose(a.r[..., 0, 0], c.r[..., 0, 0], atol=1e-12)


def test_azimuth_and_shapes(x64):
    eps, d = random_stack(1)
    a = aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI)
    np.testing.assert_allclose(aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI, sample_azimuth=2 * np.pi).r, a.r, atol=1e-13)
    assert a.r.shape == (3, 2, 2, 2) and a.T_total.shape == (3, 2, 2)
    dispersive = aniso.aniso_rt(np.stack([eps, eps]), d, np.ones(2), np.full(2, 1.5), WL, xi=XI)
    np.testing.assert_allclose(dispersive.r, a.r, atol=1e-15)
    whole = jax.vmap(lambda x: aniso.aniso_rt(eps, x, 1.0, 1.5, WL, xi=XI).r)(jnp.stack([d, 1.1 * d]))
    np.testing.assert_allclose(whole[1], aniso.aniso_rt(eps, 1.1 * d, 1.0, 1.5, WL, xi=XI).r, atol=1e-13)
    np.testing.assert_allclose(aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI, remat=True).r, a.r, atol=1e-15)
    with pytest.raises(ValueError, match="method"):
        aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI, method="x")


def test_single_precision():
    rng = np.random.default_rng(0)
    eps = np.array([crystal(rng) for _ in range(5)])
    d = np.full(5, 100e-9)
    with jax.enable_x64(True):
        exact = np.asarray(aniso.aniso_rt(eps, d, 1.0, 1.5, WL, xi=XI).r)
    with jax.enable_x64(False):
        out = aniso.aniso_rt(eps.astype(np.complex64), d, 1.0, 1.5, WL, xi=XI)
        assert out.r.dtype == jnp.complex64 and out.R.dtype == jnp.float32
        np.testing.assert_allclose(out.r, exact, atol=1e-4)


def test_thick_absorbing_layers(x64):
    """The transfer method breaks down, the scattering matrix does not."""
    eps, d = random_stack(2, n=3, loss=0.5)
    d = np.array([200e-9, 50e-6, 100e-9])
    s = aniso.aniso_rt(eps, d, 1.0, 1.5, WL[:1], xi=XI)
    top = aniso.aniso_rt(eps[:2], [200e-9, 80e-6], 1.0, 1.5, WL[:1], xi=XI)
    np.testing.assert_allclose(s.r, top.r, atol=1e-11)
    assert np.isfinite(s.r).all() and np.abs(s.t).max() < 1e-20
    broken = aniso.aniso_rt(eps, d, 1.0, 1.5, WL[:1], xi=XI, method="transfer")
    assert not np.allclose(broken.r, s.r, atol=1e-3, equal_nan=False)
    assert any("smatrix" in x for x in aniso.check_berreman_stack(eps, d, WL))
    assert not aniso.check_berreman_stack(eps[:1], d[:1], WL) and "absorbs" in aniso.check_berreman_stack(eps[:1], d[:1], WL, 1.5 + 0.1j)[0]
    assert aniso.check_smatrix_stack(eps, [1.0, 1, 1], WL) and not aniso.check_smatrix_stack(eps, d, WL)
    thick = aniso.aniso_rt(np.array([np.eye(3) * 2.25]), [1e-3], 1.0, 1.0, WL, [0.3])  # 1 mm of glass, 2000 waves
    ref = tmmax.spectrum(tmmax.make_stack([1.0, 1.5, 1.0], [1e-3]), WL, np.array([0.3]))
    np.testing.assert_allclose(thick.r[..., 0, 0], ref.r, atol=1e-10)


def test_gradients(x64):
    eps, d = random_stack(5, loss=0.05)

    def f(p, method="smatrix"):
        first = aniso.uniaxial_eps(1.5, 1.7, theta=p[0], phi=p[1])
        e = jnp.concatenate([first[None] + 0j, eps])
        return aniso.aniso_rt(e, jnp.concatenate([p[2:3] * 1e-7, jnp.asarray(d)]), 1.0, 1.5, WL, xi=jnp.array([0.0, 0.7])).R[..., 1, 0].sum()

    p = jnp.array([0.6, 0.4, 1.5])
    g = jax.grad(f)(p)
    for i in range(3):
        h = 1e-5
        assert float(g[i]) == pytest.approx(float(f(p.at[i].add(h)) - f(p.at[i].add(-h))) / (2 * h), rel=1e-7)


# ---- half-spaces -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("xi", [0.0, 0.6])
def test_crystal_waves(x64, xi):
    rng = np.random.default_rng(4)
    eps = crystal(rng, loss=0.1)
    m = halfspace.general_halfspace(eps, xi)
    P, q = oracle.crystal_waves(eps, xi)
    np.testing.assert_allclose(np.sort_complex(m.q[:2]), np.sort_complex(q), atol=1e-12)
    np.testing.assert_allclose(np.asarray(aniso.delta_matrix(eps, xi)) @ m.W, m.W * m.q, atol=1e-11)
    assert not m.flags.any() and (m.Sz[:2] > 0).all() and (m.Sz[2:] < 0).all()
    u = aniso.uniaxial_halfspace(1.6, 1.9, theta=0.7, phi=0.4, xi=xi)
    e = np.asarray(aniso.uniaxial_eps(1.6, 1.9, theta=0.7, phi=0.4))
    np.testing.assert_allclose(np.asarray(aniso.delta_matrix(e, xi)) @ u.W, u.W * u.q, atol=1e-12)
    g = halfspace.general_halfspace(e, xi)
    np.testing.assert_allclose(np.sort(u.q[:2].real), np.sort(g.q[:2].real), atol=1e-12)


def test_eigenvalues(x64):
    rng = np.random.default_rng(0)
    for scale in (0.3, 1.0, 8.0):
        M = scale * (rng.normal(size=(50, 4, 4)) + 1j * rng.normal(size=(50, 4, 4)))
        got, ref = np.asarray(jax.vmap(halfspace._eigenvalues)(jnp.asarray(M))), np.linalg.eigvals(M)
        for a, b in zip(got, ref):
            assert max(np.abs(b - x).min() for x in a) < 1e-9 * scale and max(np.abs(a - x).min() for x in b) < 1e-9 * scale
    f = lambda t: jnp.sum(halfspace._eigenvalues(jnp.asarray(M[0]) * t + t**2 * jnp.asarray(M[1])) ** 3).real
    assert float(jax.grad(f)(0.1)) == pytest.approx(float(f(0.1 + 1e-6) - f(0.1 - 1e-6)) / 2e-6, rel=1e-6)


def test_degenerate_crystal_waves(x64):
    iso = halfspace.isotropic_halfspace(1.5, 0.5)
    for m in (aniso.uniaxial_halfspace(1.5, 1.5, theta=0.4, xi=0.5), aniso.uniaxial_halfspace(1.5, 1.8, xi=0.0)):
        assert np.isfinite(m.W).all() and int(m.flags[2]) == 0
    np.testing.assert_allclose(aniso.uniaxial_halfspace(1.5, 1.5, theta=0.4, xi=0.5).q, iso.q, atol=1e-12)
    np.testing.assert_allclose(aniso.uniaxial_halfspace(1.5, 1.8, xi=0.0).W, halfspace.isotropic_halfspace(1.5, 0.0).W, atol=1e-12)
    assert bool(halfspace.general_halfspace(np.eye(3) * 2.25, 0.5).flags[0])


@pytest.mark.parametrize("kind", ["uniaxial", "general"])
def test_anisotropic_exit(x64, kind):
    eps, d = random_stack(6, n=2)
    e = np.asarray(aniso.uniaxial_eps(1.6, 1.9, theta=0.7, phi=0.4))
    exit_medium = aniso.AnisotropicHalfSpace(e, 1.6**2, 1.9**2) if kind == "uniaxial" else aniso.AnisotropicHalfSpace(e)
    out = aniso.aniso_rt(eps, d, 1.0, exit_medium, WL, xi=XI)
    for i, xi in enumerate(XI):
        r, _, power = oracle.solve(eps, d, 1.0, e, WL[0], xi)
        np.testing.assert_allclose(out.r[i, 0], r, atol=1e-10)
        np.testing.assert_allclose(out.T_total[i, 0], power, atol=1e-10)
    np.testing.assert_allclose(out.R.sum(-2) + out.T.sum(-2), 1, atol=1e-11)
    with pytest.raises(ValueError, match="needs xi"):
        aniso.aniso_rt(eps, d, exit_medium, 1.5, WL, [0.1])


def test_against_pymoosh_style_closed_form_half_wave_plate(x64):
    """A crystal plate at 45 degrees and normal incidence: two independent Fabry-Perot plates for the two axes."""
    no, ne, d = 1.54, 1.55, 28e-6
    eps = aniso.uniaxial_eps(no, ne, theta=np.pi / 2, phi=np.pi / 4)[None]
    out = aniso.aniso_rt(eps, [d], 1.0, 1.0, WL, [0.0])
    for j, wl in enumerate(WL):

        def plate(n):
            r = (1 - n) / (1 + n)
            e = np.exp(2j * np.pi * n * d / wl)
            return (1 - r * r) * e / (1 - r * r * e * e)

        to, te = plate(no), plate(ne)
        np.testing.assert_allclose(out.t[0, j], [[(to + te) / 2, (te - to) / 2], [(te - to) / 2, (to + te) / 2]], atol=1e-10)
