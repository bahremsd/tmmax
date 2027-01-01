"""PERF-07: star products in pairs give the same numbers as the scan."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from core._stacks import WL, random_stack

import tmmax
from tests.oracle.smatrix_np import rt_coherent
from tmmax.core import coherent_point, fresnel_coefficients

GRID = np.linspace(480e-9, 620e-9, 7)
ANGLES = np.array([0.0, 0.7, 1.4])


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 64, 101])
@pytest.mark.parametrize("pol", ["s", "p"])
def test_same_numbers_as_the_scan(x64, n, pol):
    nk, d = random_stack(np.random.default_rng(n), n)
    xi = nk[0].real * np.sin(0.6)
    scan, tree = (coherent_point(nk, d, WL, xi, polarization=pol, outputs=frozenset({"rt", "back"}), combine=c) for c in ("scan", "associative"))
    for name in ("r", "t", "r_back", "t_back", "R", "T"):
        np.testing.assert_allclose(getattr(tree, name), getattr(scan, name), atol=1e-12, err_msg=name)


def test_deep_stack_against_the_oracle(precision):
    nk, d = random_stack(np.random.default_rng(1), 1000)
    nk = np.where(np.arange(1002) % 7, nk.real, nk)  # mostly lossless, so that light reaches the whole stack
    stack = tmmax.make_stack([complex(x) for x in nk], d)
    out = tmmax.spectrum(stack, GRID, ANGLES, polarization="both", combine="associative")
    for pol in "sp":
        R, T = rt_coherent(np.repeat(nk[:, None], len(GRID), 1), d, GRID, ANGLES, pol)
        np.testing.assert_allclose(getattr(out, pol).R, R, atol=precision.tol(3e-4, 1e-11))
        np.testing.assert_allclose(getattr(out, pol).T, T, atol=precision.tol(3e-4, 1e-11))


def test_opaque_and_evanescent_layers_stay_finite(x64):
    stack = tmmax.make_stack([1.5, 0.2 + 3j, 1.0, 2.3, 0.2 + 3j, 1.0], [1e-3, 1e-3, 1e-7, 1e-4])
    scan, tree = (tmmax.spectrum(stack, GRID, ANGLES, polarization="p", combine=c) for c in ("scan", "associative"))
    np.testing.assert_allclose(tree.R, scan.R, atol=1e-13)
    assert (np.asarray(tree.T) == 0).all()


def test_gradients_vmap_and_incoherent_layers(x64):
    stack = tmmax.make_stack(
        [1.0, 2.3 + 0.01j, 1.46, 1.5, 1.9, 1.38, 1.0], [6e-8, 9e-8, 1e-3, 7e-8, 1e-7], incoherent=[False, False, True, False, False]
    )
    coherent = tmmax.make_stack([1.0, *[2.3 + 0.01j, 1.46] * 20, 1.5], np.linspace(5e-8, 1e-7, 40))
    for s in (stack, coherent):
        f = lambda d, c: tmmax.spectrum(s.with_thickness(d), GRID, ANGLES, polarization="u", combine=c).R  # noqa: B023
        grads = [jax.grad(lambda d: jnp.sum(f(d, c) ** 2))(s.thickness) for c in ("scan", "associative")]  # noqa: B023
        np.testing.assert_allclose(grads[1], grads[0], rtol=1e-8)
        many = jax.vmap(lambda k: f(k * s.thickness, "associative"))(jnp.array([0.9, 1.1]))  # noqa: B023
        np.testing.assert_allclose(many[1], f(1.1 * s.thickness, "scan"), atol=1e-12)


def test_the_default_is_the_scan_and_bad_values_are_named():
    stack = tmmax.make_stack([1.0, 2.3, 1.46, 1.5], [6e-8, 9e-8])
    np.testing.assert_array_equal(tmmax.spectrum(stack, GRID).r, tmmax.spectrum(stack, GRID, combine="scan").r)
    with pytest.raises(ValueError, match="combine must be one of"):
        tmmax.spectrum(stack, GRID, combine="tree")
    with pytest.raises(ValueError, match="amplitudes"):
        coherent_point(np.ones(3), np.ones(1), 1.0, 0.0, outputs=frozenset({"amplitudes"}), interface_fn=fresnel_coefficients, combine="associative")
