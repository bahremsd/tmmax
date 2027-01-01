"""Material pytrees, nk() and resolve_nk() (MAT-04), including bit-identity with the 1.x path."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.data import create_data, create_nk_list
from tmmax.io import builtin_names, load_builtin
from tmmax.materials import Constant, Gridded, Tabulated, constant, from_arrays, in_range, nk, resolve_nk


@pytest.mark.parametrize("name", [n for n in builtin_names() if isinstance(load_builtin(n), Tabulated)])
def test_builtin_tables_give_the_legacy_bits(precision, name):
    table = load_builtin(name)
    data = create_data([name, "Si"])  # padded on purpose
    m = table.n.shape[0]
    np.testing.assert_array_equal(table.wavelength_m, data[0, 0, :m])
    lo, hi = float(table.wavelength_m[0]), float(table.wavelength_m[-1])
    rng = np.random.default_rng(0)
    wl = jnp.asarray(np.concatenate([rng.uniform(0.5 * lo, 1.5 * hi, 2000), np.asarray(table.wavelength_m)[:-1]]))
    old = jax.vmap(lambda w: create_nk_list(jnp.array([0]), data, w)[0])(wl)
    np.testing.assert_array_equal(nk(table, wl), old)
    last = nk(table, table.wavelength_m[-1:])
    np.testing.assert_allclose(last[0], table.n[-1] + 1j * table.k[-1], rtol=2e-7)


def test_metadata_comes_from_the_provenance_record():
    meta = load_builtin("Al2O3").meta
    assert meta.name == "Al2O3" and "Zhukovsky" in meta.source and meta.doi
    assert hash(meta) == hash(load_builtin("Al2O3").meta)


def test_pytree_and_no_retrace(precision):
    table = from_arrays([400, 500, 600], [1.5, 1.6, 1.7], unit="nm")
    assert len(jax.tree_util.tree_leaves(table)) == 3 and len(jax.tree_util.tree_leaves(constant(1.5))) == 2
    traces = []

    @jax.jit
    def f(m, wl):
        traces.append(1)
        return nk(m, wl)

    wl = jnp.linspace(4e-7, 6e-7, 5)
    f(constant(1.5), wl)
    f(constant(1.7 + 0.1j), wl)
    assert len(traces) == 1
    assert f(table, wl).dtype == precision.complex


def test_constant_and_extrapolation(precision):
    wl = jnp.asarray([3e-7, 5e-7, 7e-7])
    np.testing.assert_allclose(nk(constant(1.5 + 0.2j), wl), np.full(3, 1.5 + 0.2j), rtol=1e-6)
    args = [400, 600], [1.0, 2.0], [0.0, 0.2]
    np.testing.assert_allclose(nk(from_arrays(*args, unit="nm"), wl), [1.0, 1.5 + 0.1j, 2 + 0.2j], rtol=1e-6)
    nan = nk(from_arrays(*args, unit="nm", extrapolation="nan"), wl)
    assert np.isnan(nan[0]) and np.isnan(nan[2]) and abs(nan[1] - (1.5 + 0.1j)) < 1e-6
    assert in_range(from_arrays(*args, unit="nm"), wl).tolist() == [False, True, False]
    with pytest.raises(ValueError, match="extrapolation"):
        nk(from_arrays(*args, unit="nm", extrapolation="magic"), wl)
    with pytest.raises(TypeError, match="Constant"):
        nk("SiO2", wl)


def test_units_of_from_arrays():
    a = from_arrays([1.0, 2.0, 3.0], [1.5, 1.6, 1.7], unit="eV")
    assert np.all(np.diff(a.wavelength_m) > 0) and a.n.tolist() == pytest.approx([1.7, 1.6, 1.5])
    b = from_arrays([10000, 20000], [1 + 0.1j, 2 + 0.2j], unit="cm-1")
    assert b.wavelength_m.tolist() == pytest.approx([0.5e-6, 1e-6]) and b.k.tolist() == pytest.approx([0.2, 0.1])
    with pytest.raises(ValueError, match="unit"):
        from_arrays([1, 2], [1, 1], unit="inch")
    with pytest.raises(ValueError, match="equal length"):
        from_arrays([1, 2], [1, 1, 1], unit="um")


def test_padding_keeps_the_values(f32):
    m = load_builtin("Ta2O5")
    wl = jnp.linspace(4e-7, 2e-6, 200)
    np.testing.assert_array_equal(nk(m, wl), nk(m.pad_to(m.n.shape[0] + 40), wl))
    with pytest.raises(ValueError):
        m.pad_to(3)


def test_resolve_nk_gathers_with_shared_gradients(x64):
    layout = jnp.array([0, 1, 0, 1, 0])
    wl = jnp.linspace(4e-7, 6e-7, 7)
    weight = jnp.arange(1.0, 6.0)

    def f(n, layout, mats):
        return jnp.sum(resolve_nk(tuple(mats(n)), layout, wl).real * weight)

    out = resolve_nk((constant(1.0), constant(2.0 + 0.1j)), layout, wl)
    assert out.shape == (7, 5) and out[0].tolist() == pytest.approx([1, 2 + 0.1j, 1, 2 + 0.1j, 1])
    shared = jax.grad(f)(2.0, layout, lambda n: (constant(1.0), Constant(n)))
    split = [
        jax.grad(f)(2.0, jnp.array([0, 1, 0, 2, 0]), lambda n, i=i: (constant(1.0), *(Constant(n) if j == i else constant(2.0) for j in range(2))))
        for i in range(2)
    ]
    assert shared == pytest.approx(sum(map(float, split)))


def test_tabulated_gradient_vs_finite_differences(x64):
    m = from_arrays([400, 500, 600], [1.5, 1.6, 1.7], [0, 0.1, 0.2], unit="nm")
    wl = jnp.array([4.3e-7, 5.5e-7])

    def f(n):
        return jnp.sum(jnp.abs(nk(Tabulated(m.wavelength_m, n, m.k), wl)) ** 2)

    g = jax.grad(f)(m.n)
    for i in range(3):
        step = 1e-6 * jnp.eye(3)[i]
        assert g[i] == pytest.approx((f(m.n + step) - f(m.n - step)) / 2e-6, rel=1e-6)


def test_gridded_checks_its_grid(precision):
    wl = jnp.linspace(4e-7, 6e-7, 4)
    g = Gridded(wl, jnp.ones(4), jnp.zeros(4), jnp.ones(4, bool))
    np.testing.assert_array_equal(nk(g, wl), np.ones(4))
    with pytest.raises(ValueError, match="grid of 4 points"):
        nk(g, wl[:3])
