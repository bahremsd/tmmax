"""Which material should each layer be? Genetic search, a differentiable relaxation, and flip-flop.

The layout of a stack is data, so all candidate designs run in one compiled program. Candidates are material slots of the stack (numbers in
``stack.layout``).
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from ..api import Stack, make_stack
from ..design import TargetSet, merit
from ..materials import nk
from ..stack import merge_identical

__all__ = [
    "MaterialSearch",
    "RelaxedDesign",
    "SoftIndex",
    "allowed_mask",
    "candidate_stack",
    "discretize",
    "flip_flop",
    "genetic_materials",
    "relaxed_stack",
    "train_relaxed",
]


def candidate_stack(incident, candidates: Sequence, exit, *, n_layers: int, thickness) -> Stack:
    """A stack with ``n_layers`` layers that cycle through the candidates (host side). Slot 0 is the incidence medium, slots ``1..M`` the candidates."""
    base = make_stack([incident, *candidates, exit], [1e-7] * len(candidates))
    if len(base.materials) != len(candidates) + 2:
        raise ValueError("incidence medium, candidates and exit medium must all be different objects")
    slots = np.asarray(base.layout)
    layers = slots[1:-1][np.arange(n_layers) % len(candidates)]
    d = jnp.broadcast_to(jnp.asarray(thickness, base.thickness.dtype), (n_layers,))
    return Stack(base.materials, jnp.asarray([slots[0], *layers, slots[-1]], jnp.int32), d)


def allowed_mask(n_layers: int, n_candidates: int, forbidden: dict[int, Sequence[int]] | None = None) -> np.ndarray:
    """``(n_layers, M)`` bool. ``forbidden={0: [1]}``: layer 0 must not be candidate 1 (for example not hygroscopic on top)."""
    mask = np.ones((n_layers, n_candidates), bool)
    for layer, bad in (forbidden or {}).items():
        mask[layer, list(bad)] = False
    if not mask.any(1).all():
        raise ValueError(f"layer {int(np.argmin(mask.any(1)))} has no allowed material")
    return mask


class MaterialSearch(NamedTuple):
    """Best stack, its value, and the best value of every generation."""

    stack: Stack  # the best design
    value: Array
    history: Array  # best merit after every generation


def _with(stack, layers, d):
    return dataclasses.replace(stack, layout=stack.layout.at[1:-1].set(layers), thickness=d)


@partial(jax.jit, static_argnames=("pop_size", "generations", "polish_every", "polish_steps", "n_elite"))
def _evolve(key, stack, targets, slots, logits, limits, pop_size, generations, polish_every, polish_steps, n_elite, p_mut, p_cross):
    n = stack.n_layers
    low, high = limits
    dtype = stack.thickness.dtype
    fitness = lambda c, d: merit(_with(stack, slots[c], d), targets)
    span = high - low

    k0, k1, k2 = jax.random.split(key, 3)
    pick = jax.random.categorical(k0, logits, shape=(pop_size, n))
    d = low + span * jax.random.uniform(k1, (pop_size, n), dtype)
    same = jnp.argmax(slots[None] == stack.layout[1:-1][:, None], 1)
    pick, d = pick.at[0].set(same), d.at[0].set(stack.thickness)
    value = jax.vmap(fitness)(pick, d)

    def polish(c, d):  # a few projected gradient steps with a step size that adapts to success
        f = lambda x: fitness(c, low + span * x) ** 2

        def step(state, _):
            x, best, rate = state
            g = jax.grad(f)(x)
            new = jnp.clip(x - rate * g / (jnp.linalg.norm(g) + 1e-30), 0, 1)
            v = f(new)
            better = v < best
            return (jnp.where(better, new, x), jnp.where(better, v, best), rate * jnp.where(better, 1.3, 0.4)), None

        x0 = (d - low) / span
        (x, v, _), _ = lax.scan(step, (x0, f(x0), jnp.asarray(0.05, dtype)), None, length=polish_steps)
        return low + span * x, jnp.sqrt(v)

    def generation(state, inputs):
        pick, d, value = state
        key, number = inputs
        a, b, c, e, g, h = jax.random.split(key, 6)
        duel = jax.random.randint(a, (2, 2, pop_size), 0, pop_size)
        parents = jnp.where(value[duel[0]] < value[duel[1]], duel[0], duel[1])
        swap = (jax.random.uniform(b, (pop_size, n)) < 0.5) & (jax.random.uniform(c, (pop_size, 1)) < p_cross)
        new_pick = jnp.where(swap, pick[parents[1]], pick[parents[0]])
        new_d = jnp.where(swap, d[parents[1]], d[parents[0]])
        change = jax.random.uniform(e, (pop_size, n)) < p_mut / n
        new_pick = jnp.where(change, jax.random.categorical(g, logits, shape=(pop_size, n)), new_pick)
        new_d = jnp.clip(new_d + 0.05 * span * jax.random.normal(h, (pop_size, n), dtype), low, high)
        new_value = jax.vmap(fitness)(new_pick, new_d)
        all_ = [jnp.concatenate(v) for v in ((pick, new_pick), (d, new_d), (value, new_value))]
        order = jnp.argsort(jnp.where(jnp.isfinite(all_[2]), all_[2], jnp.inf))[:pop_size]
        pick, d, value = (v[order] for v in all_)
        if polish_every:
            better_d, better = jax.vmap(polish)(pick[:n_elite], d[:n_elite])
            now = number % polish_every == polish_every - 1
            d = d.at[:n_elite].set(jnp.where(now, better_d, d[:n_elite]))
            value = value.at[:n_elite].set(jnp.where(now, better, value[:n_elite]))
        return (pick, d, value), jnp.min(value)

    (pick, d, value), history = lax.scan(generation, (pick, d, value), (jax.random.split(k2, generations), jnp.arange(generations)))
    i = jnp.argmin(value)
    return _with(stack, slots[pick[i]], d[i]), value[i], history


def genetic_materials(
    key,
    stack: Stack,
    targets: TargetSet,
    *,
    candidates: Sequence[int],
    bounds=(5e-9, 250e-9),
    allowed=None,
    pop_size: int = 96,
    generations: int = 150,
    polish_every: int = 10,
    polish_steps: int = 8,
    n_elite: int = 4,
    p_mut=1.0,
    p_cross=0.8,
) -> MaterialSearch:
    """Genetic search over the material and the thickness of every layer; every ``polish_every`` generations the best designs are refined by gradients.

    ``candidates`` are material slots and ``allowed (N, M)`` comes from :func:`allowed_mask`. ``stack`` is one member of the first population, so the
    result is never worse. Refine it afterwards with ``tmmax.design.refine``.
    """
    slots = jnp.asarray(candidates, jnp.int32)
    mask = np.ones((stack.n_layers, len(candidates)), bool) if allowed is None else np.asarray(allowed, bool)
    if mask.shape != (stack.n_layers, len(candidates)) or not mask.any(1).all():
        raise ValueError(f"allowed must have the shape {(stack.n_layers, len(candidates))} and at least one True per row")
    logits = jnp.where(jnp.asarray(mask), 0.0, -jnp.inf)
    limits = tuple(jnp.asarray(b, stack.thickness.dtype) for b in bounds)
    out = _evolve(key, stack, targets, slots, logits, limits, pop_size, generations, polish_every, polish_steps, n_elite, p_mut, p_cross)
    return MaterialSearch(*out)


# ---- relaxation ------------------------------------------------------------------------------------------------------


@partial(jax.tree_util.register_dataclass, data_fields=["materials", "weights"], meta_fields=[])
@dataclasses.dataclass(frozen=True, eq=False)
class SoftIndex:
    """Weighted mean of the permittivities of several materials: a stand-in during optimization, not a physical mixture."""

    materials: tuple
    weights: Array


@nk.register
def _(m: SoftIndex, wavelength_m):
    eps = sum(w * nk(x, wavelength_m) ** 2 for w, x in zip(m.weights, m.materials))
    return jnp.sqrt(eps + 0j)


class RelaxedDesign(NamedTuple):
    """Logits ``(n_layers, n_materials)`` and thicknesses of a design with blended materials."""

    logits: Array  # (N, M)
    thickness: Array  # (N,)


def relaxed_stack(design: RelaxedDesign, stack: Stack, candidates: Sequence[int], *, temperature=1.0, key=None, hard: bool = False) -> Stack:
    """Stack whose layers are weighted means of the candidates, ``softmax(logits / temperature)``.

    ``key`` adds Gumbel noise. ``hard=True`` uses the best material in the forward pass and the soft gradient (straight-through estimator).
    """
    z = design.logits
    if key is not None:
        z = z + jax.random.gumbel(key, z.shape, z.dtype)
    soft = jax.nn.softmax(z / temperature, -1)
    if hard:
        soft = soft + lax.stop_gradient(jax.nn.one_hot(jnp.argmax(z, -1), z.shape[-1], dtype=z.dtype) - soft)
    options = tuple(stack.materials[i] for i in candidates)
    layers = tuple(SoftIndex(options, soft[j]) for j in range(stack.n_layers))
    outer = stack.materials[int(np.asarray(stack.layout)[0])], stack.materials[int(np.asarray(stack.layout)[-1])]
    return Stack((outer[0], *layers, outer[1]), jnp.arange(stack.n_layers + 2, dtype=jnp.int32), design.thickness)


def train_relaxed(
    stack: Stack,
    targets: TargetSet,
    *,
    candidates: Sequence[int],
    key=None,
    steps: int = 400,
    learning_rate=0.05,
    tau=(1.0, 0.05),
    scale=1e-7,
    bounds=(0.0, 400e-9),
) -> tuple[RelaxedDesign, Array]:
    """Adam on the logits and thicknesses while the temperature falls from ``tau[0]`` to ``tau[1]``. Returns the design and the merit history."""
    n, m, dtype = stack.n_layers, len(candidates), stack.thickness.dtype
    start = (jnp.zeros((n, m), dtype) if key is None else 0.1 * jax.random.normal(key, (n, m), dtype), stack.thickness / scale)
    low, high = (b / scale for b in bounds)

    def loss(p, t):
        return merit(relaxed_stack(RelaxedDesign(p[0], p[1] * scale), stack, candidates, temperature=t), targets) ** 2

    def step(state, i):
        p, mean, square = state
        t = tau[0] * (tau[1] / tau[0]) ** (i / max(steps - 1, 1))
        value, g = jax.value_and_grad(loss)(p, t)
        mean = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, mean, g)
        square = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, square, g)
        fix = lambda a, b: a / (1 - 0.9 ** (i + 1)) / (jnp.sqrt(b / (1 - 0.999 ** (i + 1))) + 1e-12)
        logits, d = jax.tree_util.tree_map(lambda x, a, b: x - learning_rate * fix(a, b), p, mean, square)
        return ((logits, jnp.clip(d, low, high)), mean, square), jnp.sqrt(value)

    zero = jax.tree_util.tree_map(jnp.zeros_like, start)
    (p, _, _), history = jax.jit(lambda s: lax.scan(step, s, jnp.arange(steps, dtype=dtype)))((start, zero, zero))
    return RelaxedDesign(p[0], p[1] * scale), history


def discretize(design: RelaxedDesign, stack: Stack, candidates: Sequence[int], *, merge: bool = True) -> Stack:
    """Take the best material of every layer (host side) and join equal neighbours."""
    out = _with(stack, jnp.asarray(candidates, jnp.int32)[jnp.argmax(design.logits, -1)], design.thickness)
    return merge_identical(out) if merge else out


# ---- flip-flop -------------------------------------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("max_flips", "chunk_size"))
def _flip(stack, targets, pair, max_flips, chunk_size):
    low, high = pair
    n = stack.n_layers

    def step(state, _):
        layers, value, done = state
        flipped = lambda i: layers.at[i].set(low + high - layers[i])
        values = lax.map(lambda i: merit(_with(stack, flipped(i), stack.thickness), targets), jnp.arange(n), batch_size=chunk_size)
        i = jnp.argmin(values)
        better = ~done & (values[i] < value)
        return (jnp.where(better, flipped(i), layers), jnp.where(better, values[i], value), ~better), jnp.where(better, values[i], value)

    start = stack.layout[1:-1], merit(stack, targets), jnp.asarray(False)
    (layers, value, _), history = lax.scan(step, start, None, length=max_flips)
    return _with(stack, layers, stack.thickness), value, history


def flip_flop(
    stack: Stack, targets: TargetSet, *, pair: tuple[int, int], max_flips: int = 100, chunk_size: int = 64, merge: bool = True
) -> MaterialSearch:
    """Improve a design on a fine grid of thin sublayers: every step tries to switch each sublayer between the two materials ``pair`` and keeps the best.

    After W. H. Southwell, Appl. Opt. 24, 457 (1985). ``merge`` joins equal neighbours at the end.
    """
    if not set(np.asarray(stack.layout)[1:-1].tolist()) <= set(pair):
        raise ValueError(f"every layer must be one of the materials {pair}")
    out, value, history = _flip(stack, targets, tuple(jnp.asarray(p, jnp.int32) for p in pair), max_flips, chunk_size)
    return MaterialSearch(merge_identical(out) if merge else out, value, history)
