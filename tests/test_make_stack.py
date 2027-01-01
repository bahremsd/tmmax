"""Stack pytree and the make_stack edge builder (API-03)."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.materials import constant, resolve_nk
from tmmax.stack import merge_identical


def test_round_trip_and_dedupe():
    s = tmmax.make_stack(["Air", "TiO2", "SiO2", "TiO2", "Air"], [1e-7, 2e-7, 3e-7])
    assert len(s.materials) == 3 and s.layout.tolist() == [0, 1, 2, 1, 0] and s.layout.dtype == jnp.int32
    assert s.incoherent == () and s.n_layers == 3
    out = jax.jit(lambda s: s)(s)
    for a, b in zip(jax.tree_util.tree_leaves(s), jax.tree_util.tree_leaves(out)):
        np.testing.assert_array_equal(a, b)


def test_layout_does_not_depend_on_the_hash_seed():
    code = "import tmmax; print(tmmax.make_stack(['Air','ZnS','SiO2','ZnS','MgF2','Air'], [1e-7]*4).layout.tolist())"
    outs = {
        subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True).stdout
        for seed in ("1", "2")
    }
    assert outs == {"[0, 1, 2, 1, 3, 0]\n"}


def test_numbers_objects_and_padding(precision):
    m = constant(2.0)
    s = tmmax.make_stack([1, m, 1.5 + 0.01j, m, 1.0], [1e-7] * 3, n_mat_max=6)
    assert s.layout.tolist() == [0, 1, 2, 1, 0] and len(s.materials) == 6
    assert float(s.materials[2].k) == pytest.approx(0.01)
    assert s.thickness.dtype == precision.real
    assert tmmax.make_stack([1.0, 1.5], []).n_layers == 0
    assert tmmax.make_stack([1.0, 1.5, 1.0], [0]).thickness.dtype == precision.real


def test_incoherent_is_canonical():
    a, b, c = (tmmax.make_stack([1, 2, 1], [1e-3], incoherent=f) for f in (None, [False], np.array([0])))
    assert a.incoherent == b.incoherent == c.incoherent == ()
    structure = jax.tree_util.tree_structure
    assert structure(a) == structure(b)
    assert structure(tmmax.make_stack([1, 2, 1], [1e-3], incoherent=[True])) != structure(a)


def test_swaps_do_not_recompile():
    f = jax.jit(lambda s, wl: resolve_nk(s.materials, s.layout, wl))
    wl = jnp.linspace(4e-7, 5e-7, 3)
    for layers in (["Air", 1.8, "SiO2", 1.0], ["Air", 2.1, "SiO2", 1.0]):
        s = tmmax.make_stack(layers, [1e-7, 1e-7])
        f(s, wl)
    s = tmmax.stack.Stack(s.materials, s.layout[jnp.array([0, 2, 1, 3])], s.thickness)
    f(s, wl)
    assert f._cache_size() == 1


def test_errors():
    make = tmmax.make_stack
    with pytest.raises(ValueError, match="one value per layer"):
        make(["Air", "SiO2", "Air"], [1e-7, 1e-7])
    with pytest.raises(ValueError, match=r"got -5e-08 at index 1"):
        make(["Air", "SiO2", "SiO2", "Air"], [1e-7, -5e-8])
    with pytest.raises(TypeError, match=r"layers\[1\] is a list"):
        make(["Air", ["SiO2"], "Air"], [1e-7])
    with pytest.raises(ValueError, match="n_mat_max"):
        make(["Air", "SiO2", "TiO2"], [1e-7], n_mat_max=2)
    with pytest.raises(ValueError, match="one flag per layer"):
        make(["Air", "SiO2", "TiO2"], [1e-7], incoherent=[True, False])
    with pytest.raises(tmmax.validate.UnknownMaterialError, match="Did you mean: 'TiO2'"):
        make(["Air", "tio2", "Air"], [1e-7])
    with pytest.raises(ValueError, match="gain in the exit"):
        make(["Air", 1.5, 1.5 - 0.1j], [1e-7])
    with pytest.raises(ValueError, match="at least"):
        make(["Air"], [])


def test_merge_identical():
    s = tmmax.make_stack([1, 2, 2, 1.5, 1.5, 1], [1e-7, 2e-7, 1e-7, 1e-7], incoherent=[0, 0, 0, 1])
    m = merge_identical(s)
    assert m.layout.tolist() == [0, 1, 2, 2, 0] and m.incoherent == (False, False, True)
    np.testing.assert_allclose(m.thickness, [3e-7, 1e-7, 1e-7])


def test_tracers_are_refused_with_a_hint():
    with pytest.raises(TypeError, match="with_thickness"):
        jax.jit(lambda d: tmmax.make_stack([1, 2, 1], d).thickness)(jnp.ones(1) * 1e-7)
