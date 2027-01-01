"""Thickness maps and the response of every place on a part (MFG-09), whole parts (MFG-10)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import manufacturing as mfg

H = 0.6
GRID = mfg.part_grid(0.2, 9)
SOURCE = mfg.PointSource((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0])
def test_static_holder_closed_form(precision, exponent):
    m = mfg.relative_thickness_map(mfg.StaticHolder(H, spin=False), SOURCE._replace(exponent=exponent), GRID)
    r2 = np.sum(np.asarray(GRID) ** 2, -1)
    np.testing.assert_allclose(m, (1 + r2 / H**2) ** (-(exponent + 3) / 2), rtol=precision.tol(1e-6, 1e-12))


def test_knudsen_sphere(precision):
    R = 0.5
    dome = mfg.Dome(R, center_height=R, spin=False)  # the source lies on the sphere
    np.testing.assert_allclose(mfg.relative_thickness_map(dome, SOURCE, GRID), 1, atol=precision.tol(2e-6, 1e-12))


def test_rotation_reference_and_mask(precision):
    off = SOURCE._replace(position=(0.25, 0.0, 0.0))
    ring = 0.08 * np.stack([np.cos(np.linspace(0, 6, 7)), np.sin(np.linspace(0, 6, 7))], -1)[None]
    holder = mfg.StaticHolder(H, spin=True)
    m = mfg.relative_thickness_map(holder, off, ring)
    np.testing.assert_allclose(m, m[0, 0], rtol=precision.tol(1e-5, 1e-10))
    a = mfg.relative_thickness_map(holder, off, GRID)
    b = mfg.relative_thickness_map(holder, off, GRID, reference_xy=(0.05, 0.0))
    assert float(a[4, 4]) == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(a / b, a[0, 0] / b[0, 0], rtol=1e-5)
    square = lambda s: mfg.Mask(np.array([[-s, -s], [s, -s], [s, s], [-s, s]]), 0.3)
    static = mfg.StaticHolder(H, spin=False)
    free = mfg.relative_thickness_map(static, SOURCE, GRID, reference_xy=(0.09, 0.09))
    masked = mfg.relative_thickness_map(static, SOURCE, GRID, mask=square(0.02), reference_xy=(0.09, 0.09))
    assert float(masked[4, 4]) == 0 and float(masked[0, 0]) == pytest.approx(float(free[0, 0]))
    np.testing.assert_array_equal(mfg.relative_thickness_map(static, SOURCE, GRID, mask=square(0.0), reference_xy=(0.09, 0.09)), free)


def test_planetary(x64):
    holder = mfg.Planetary(0.35, H, 0.1, 2.37, n_time=2048, n_rev=8)
    source = SOURCE._replace(position=(0.2, 0.0, 0.0))
    assert mfg.check_time_resolution(holder, source, GRID) < 1e-4
    a, b = (mfg.relative_thickness_map(mfg.Planetary(0.35, H, 0.0, g, 4096, 8), source, GRID) for g in (1.0, 3.3))
    assert float(jnp.abs(a - b).max()) > 1e-3
    # a rotating part that is far from a resonance has a map that depends on the radius only
    m = mfg.relative_thickness_map(holder, source, GRID)
    np.testing.assert_allclose(m, m[::-1], atol=2e-4)

    def corner(v):
        h = mfg.Planetary(0.35, v[1], 0.1, v[0], 512, 4)
        return mfg.relative_thickness_map(h, source._replace(exponent=v[2]), GRID, pixel_chunk=None)[0, 1]

    v = jnp.array([2.37, H, 1.3])
    g = jax.grad(corner)(v)
    for i in range(3):
        fd = float(corner(v.at[i].add(1e-6)) - corner(v.at[i].add(-1e-6))) / 2e-6
        assert float(g[i]) == pytest.approx(fd, rel=1e-5)


def test_layer_maps():
    maps = mfg.material_maps(mfg.StaticHolder(H, spin=False), [SOURCE, SOURCE._replace(exponent=2.0)], GRID)
    d = mfg.layer_thickness_maps(np.array([1e-7, 2e-7, 3e-7]), [0, 1, 0], maps)
    assert d.shape == (3, 9, 9)
    np.testing.assert_allclose(d[2], 3 * d[0], rtol=1e-5)


# ---- spatial response ------------------------------------------------------------------------------------------------

WL0 = 600e-9
H1, L1 = WL0 / 4 / 2.3, WL0 / 4 / 1.45


class _Stacks:
    """Built on demand, in the precision of the running test."""

    @property
    def filter(self):
        return tmmax.make_stack([1.0, *[2.3, 1.45] * 4, 2.3, 2.3, *[1.45, 2.3] * 4, 1.52], [*[H1, L1] * 4, H1, H1, *[L1, H1] * 4])


S = _Stacks()


def test_peak_follows_the_thickness(x64):
    scale = 1 + 0.02 * np.linspace(-1, 1, 5)
    maps = np.asarray(S.filter.thickness)[:, None, None] * scale[None, None, :]
    wl = np.linspace(580e-9, 620e-9, 801)
    out = mfg.spatial_map(S.filter, maps, wl)
    assert out.T.shape == (1, 5, 1, 801)
    centre = float(mfg.feature_wavelength_map(out.T[0, 2, 0], wl))
    np.testing.assert_allclose(mfg.feature_wavelength_map(out.T[..., 0, :], wl)[0], scale * centre, rtol=1e-4)
    for side in ("rising", "falling"):
        e = mfg.feature_wavelength_map(out.T[..., 0, :], wl, feature="edge", edge=side, relative=True)[0]
        np.testing.assert_allclose(e, scale * e[2], rtol=1e-4)
    small = mfg.spatial_map(S.filter, maps, wl, chunk_size=2, reducer=lambda s: s.T[0].max())
    np.testing.assert_allclose(small, out.T[..., 0, :].max(-1), rtol=1e-10)
    np.testing.assert_allclose(out.R[0, 2, 0], tmmax.spectrum(S.filter, wl).R[0], atol=1e-12)
    assert np.isnan(mfg.feature_wavelength_map(jnp.ones(10), jnp.arange(10.0)))
    assert float(mfg.feature_wavelength_map(-((jnp.arange(11.0) - 4.3) ** 2), jnp.arange(11.0))) == pytest.approx(4.3)
    assert float(mfg.feature_wavelength_map((jnp.arange(11.0) - 4.3) ** 2, jnp.arange(11.0), feature="valley")) == pytest.approx(4.3)
    with pytest.raises(ValueError, match="feature"):
        mfg.feature_wavelength_map(jnp.ones(3), jnp.arange(3.0), feature="hill")


def test_statistics():
    m = np.array([[0.9, 1.0], [1.0, 1.1]])
    s = mfg.uniformity_metrics(m)
    assert [float(v) for v in s] == pytest.approx([0.9, 1.1, 1.0, np.std(m), 10.0], rel=1e-5)
    masked = mfg.uniformity_metrics(m, np.array([[False, True], [True, True]]))
    assert float(masked.minimum) == 1 and float(masked.mean) == pytest.approx(3.1 / 3, rel=1e-6)
    grid = np.asarray(mfg.part_grid(2.0, 201))
    good = np.sum(grid**2, -1) < 0.7**2
    assert float(mfg.area_yield(good)) == pytest.approx(np.pi * 0.49 / 4, rel=1e-2)
    assert float(mfg.clear_aperture_radius(good, grid)) == pytest.approx(0.7, abs=0.01)


# ---- whole parts -----------------------------------------------------------------------------------------------------


def design():
    return tmmax.make_stack([1.0, 2.3, 1.45, 2.3, 1.52], [60e-9, 95e-9, 60e-9])


UNIFORMITY = mfg.Uniformity(mfg.StaticHolder(H, spin=False), (None, SOURCE, SOURCE._replace(exponent=2.0), None))


def test_perfect_process_returns_the_design():
    p = mfg.Process(mfg.IndependentErrors(mfg.RelativeNormal(0.0)))
    out = mfg.simulate_deposition(design(), p, jax.random.key(0), xy_grid=GRID)
    np.testing.assert_array_equal(out.reference_thickness, design().thickness)
    np.testing.assert_array_equal(out.thickness_maps[:, 3, 3], design().thickness)


def test_deposition_is_its_parts(precision):
    model, key = mfg.RelativeNormal(0.02), jax.random.key(5)
    p = mfg.Process(mfg.IndependentErrors(model), UNIFORMITY, mfg.MaterialIndexOffset(0.01))
    out = mfg.simulate_deposition(design(), p, key, xy_grid=GRID)
    k_control, _ = jax.random.split(key)
    d = mfg.errors.draw_thickness(model, k_control, design().thickness, design().layout[1:-1])
    np.testing.assert_array_equal(out.reference_thickness, d)
    maps = mfg.material_maps(UNIFORMITY.holder, UNIFORMITY.sources[1:3], GRID)
    np.testing.assert_allclose(out.thickness_maps, mfg.layer_thickness_maps(d, [0, 1, 0], maps), rtol=1e-6)
    assert float(out.index_dn[0]) == 0 == float(out.index_dn[-1]) and float(out.index_dn[1]) != 0
    wl = np.linspace(500e-9, 700e-9, 5)
    response = mfg.fabricated_response(design(), out, wl)
    n = [1.0, 2.3 * (1 + float(out.index_dn[1])), 1.45 * (1 + float(out.index_dn[2])), 2.3 * (1 + float(out.index_dn[1])), 1.52]
    np.testing.assert_allclose(response.R[4, 4], tmmax.spectrum(tmmax.make_stack(n, d), wl).R, atol=precision.tol(1e-5, 1e-9))
    keys = jax.random.split(key, 4)
    many = jax.vmap(lambda k: mfg.simulate_deposition(design(), p, k, xy_grid=GRID))(keys)
    np.testing.assert_allclose(
        many.reference_thickness[2], mfg.simulate_deposition(design(), p, keys[2], xy_grid=GRID).reference_thickness, rtol=1e-6
    )


def test_process_model_in_monte_carlo():
    p = mfg.Process(mfg.IndependentErrors(mfg.RelativeNormal(0.02)), UNIFORMITY)
    model = mfg.ProcessModel(p, design(), GRID)
    out = mfg.monte_carlo(lambda r: r.thickness_maps[0].mean() * 1e9, model.nominal(), model, jax.random.key(0), n_samples=400)
    assert float(out.nominal) == pytest.approx(60, rel=1e-5) and float(out.std) == pytest.approx(1.2, rel=0.15)
