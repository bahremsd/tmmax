import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax.core import CoreResult, PolPair, absorptance, check_outputs, normalize_polarization, unpolarized


def _res(r, back=False):
    x = jnp.asarray(r)
    extra = dict(R_back=x + 0.1, T_back=0.5 - x) if back else {}
    return CoreResult(x + 0j, x + 1j, x, 1 - x, **extra)


def test_none_fields_survive_jit_and_vmap():
    out = jax.jit(jax.vmap(lambda x: _res(x)))(jnp.arange(3.0))
    assert out.r_back is None and out.layers is None and out.R.shape == (3,)
    pair = jax.vmap(lambda x: PolPair(_res(x), _res(2 * x)))(jnp.arange(3.0))
    assert isinstance(pair, PolPair) and pair.p.R.shape == (3,)


def test_treedef_depends_on_the_requested_fields_only():
    td = jax.tree_util.tree_structure
    assert td(_res(0.1)) == td(_res(0.3))
    assert td(_res(0.1)) != td(_res(0.1, back=True))


def test_check_outputs():
    assert check_outputs(frozenset({"rt", "back"})) == {"rt", "back"}
    with pytest.raises(TypeError):
        check_outputs({"rt"})
    with pytest.raises(ValueError, match="fields"):
        check_outputs(frozenset({"fields"}))
    with pytest.raises(NotImplementedError, match="amplitudes"):
        check_outputs(frozenset({"amplitudes"}), implemented=frozenset({"rt", "back"}))


def test_helpers():
    a, b = _res(0.25, back=True), _res(0.5, back=True)
    assert float(absorptance(a)) == 0.0
    assert float(absorptance(a, back=True)) == pytest.approx(1 - 0.35 - 0.25)
    mean = unpolarized(PolPair(a, b))
    assert mean.r is None and mean.t is None and mean.layers is None
    np.testing.assert_array_equal(mean.R, 0.5 * (a.R + b.R))
    np.testing.assert_array_equal(mean.T_back, 0.5 * (a.T_back + b.T_back))
    assert unpolarized(PolPair(_res(0.1), _res(0.2))).R_back is None


def test_normalize_polarization():
    assert [normalize_polarization(p) for p in ("s", "p", "both", "u", "unpolarized")] == ["s", "p", "both", "u", "u"]
    for bad in ("S", True, ["s", "p"], None):
        with pytest.raises(ValueError, match="'both'"):
            normalize_polarization(bad)
