"""Search over materials (DES-15)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax import design
from tmmax.experimental import materials_choice as mc
from tmmax.materials import constant

WL = np.linspace(500e-9, 600e-9, 9)


def targets(value=1.0, wl=WL):
    return design.compile_targets([design.spectral_target("R", wl, value)])


def start(n=8):
    return mc.candidate_stack(1.0, [constant(1.45), constant(1.8), constant(2.3)], constant(1.52), n_layers=n, thickness=80e-9)


def slots(stack):
    return list(range(1, 4)) if len(stack.materials) == 5 else None


def test_candidates_and_masks():
    s = start(5)
    assert s.n_layers == 5 and len(s.materials) == 5
    m = mc.allowed_mask(5, 3, {0: [2], 4: [0, 1]})
    assert m.sum() == 12 and not m[0, 2]
    with pytest.raises(ValueError, match="layer 1"):
        mc.allowed_mask(3, 2, {1: [0, 1]})


def test_genetic_search_finds_a_mirror(x64):
    s = start()
    ids = sorted(set(np.asarray(s.layout[1:-1]).tolist()))
    mask = mc.allowed_mask(8, 3, {0: [0]})
    out = mc.genetic_materials(jax.random.key(0), s, targets(), candidates=ids, allowed=mask, pop_size=64, generations=60)
    assert float(out.value) < float(design.merit(s, targets()))
    assert (np.diff(out.history) <= 1e-12).all()
    index = np.array([float(out.stack.materials[i].n) for i in np.asarray(out.stack.layout[1:-1])])
    assert index[0] != 1.45
    best = design.refine(out.stack, targets())
    mirror = tmmax.make_stack([1.0, *[2.3, 1.45] * 4, 1.52], [550e-9 / 4 / n for n in [2.3, 1.45] * 4])
    ideal = design.refine(mirror, targets())
    assert float(best.value) < 1.1 * float(ideal.value)
    with pytest.raises(ValueError, match="allowed"):
        mc.genetic_materials(jax.random.key(0), s, targets(), candidates=ids, allowed=np.zeros((8, 3)))


def test_relaxed_design(x64):
    s = start(6)
    ids = sorted(set(np.asarray(s.layout[1:-1]).tolist()))
    one = mc.RelaxedDesign(60.0 * jax.nn.one_hot(jnp.array([0, 1, 2, 0, 1, 2]), 3), s.thickness)
    np.testing.assert_allclose(tmmax.spectrum(mc.relaxed_stack(one, s, ids), WL).R, tmmax.spectrum(s, WL).R, atol=1e-10)
    soft = mc.RelaxedDesign(jnp.zeros((6, 3)).at[:, 1].set(0.3), s.thickness)
    hard = mc.relaxed_stack(soft, s, ids, hard=True)
    middle = tmmax.make_stack([1.0, *[1.8] * 6, 1.52], s.thickness)
    np.testing.assert_allclose(tmmax.spectrum(hard, WL).R, tmmax.spectrum(middle, WL).R, atol=1e-10)
    g = jax.grad(lambda z: tmmax.spectrum(mc.relaxed_stack(soft._replace(logits=z), s, ids, hard=True), WL).R.mean())(soft.logits)
    assert np.isfinite(g).all() and np.abs(g).max() > 0
    out, history = mc.train_relaxed(s, targets(), candidates=ids, key=jax.random.key(1), steps=250)
    assert float(history[-1]) < 0.7 * float(history[0])
    final = mc.discretize(out, s, ids)
    assert float(design.merit(final, targets())) < 0.8 * float(design.merit(s, targets()))


def test_flip_flop(x64):
    lo, hi = constant(1.45), constant(2.3)
    grid = tmmax.make_stack([1.0, *[lo, hi] * 30, 1.52], [10e-9] * 60)
    pair = tuple(sorted(set(np.asarray(grid.layout[1:-1]).tolist())))
    uniform = jnp.asarray([grid.layout[0], *[pair[0]] * 60, grid.layout[-1]], jnp.int32)
    import dataclasses

    grid = dataclasses.replace(grid, layout=uniform)
    out = mc.flip_flop(grid, targets(), pair=pair, max_flips=60)
    assert float(out.value) < 0.5 * float(design.merit(grid, targets())) and out.stack.n_layers < 60
    assert (np.diff(out.history) <= 1e-12).all()
    np.testing.assert_allclose(out.stack.thickness.sum(), 600e-9)
    with pytest.raises(ValueError, match="one of the materials"):
        mc.flip_flop(grid, targets(), pair=(0, pair[0] + 40))
