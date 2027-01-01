"""Errors of the refractive index: a wrong density, a gradient, or a wrong model parameter."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..api import spectrum
from ..materials import nk
from ..stack import Stack
from .errors import draw_thickness

__all__ = [
    "IndexObservable",
    "IndexParams",
    "Inhomogeneity",
    "JointErrors",
    "LayerIndexNoise",
    "MaterialIndexOffset",
    "ParamOffset",
    "ScaledNK",
    "prepare_index_stack",
    "sample_index_offsets",
    "with_index_offsets",
]


@partial(jax.tree_util.register_dataclass, data_fields=["material", "dn", "dk"], meta_fields=[])
@dataclass(frozen=True, eq=False)
class ScaledNK:
    """A material with relative index errors: ``n (1 + dn) + i k (1 + dk)``."""

    material: Any
    dn: ArrayLike = 0.0
    dk: ArrayLike = 0.0


@nk.register
def _(m: ScaledNK, wavelength_m):
    z = nk(m.material, wavelength_m)
    return z.real * (1 + m.dn) + 1j * z.imag * (1 + m.dk)


class MaterialIndexOffset(NamedTuple):
    """One relative error of n and k per material slot and run."""

    sigma_n: ArrayLike
    sigma_k: ArrayLike = 0.0


class LayerIndexNoise(NamedTuple):
    """An error per layer. Give every layer its own slot with ``prepare_index_stack(split="all")``."""

    sigma_n: ArrayLike
    sigma_k: ArrayLike = 0.0


class Inhomogeneity(NamedTuple):
    """A linear index gradient through each layer: relative change from top to bottom, standard deviation."""

    sigma_grad: ArrayLike


class ParamOffset(NamedTuple):
    """Relative errors of the numbers inside the materials: a pytree shaped like ``stack.materials``."""

    sigma: Any


class IndexParams(NamedTuple):
    """One produced part: thicknesses and relative index errors per slot, index gradient per layer."""

    d: Array
    dn: Array
    dk: Array
    grad: Array | float = 0.0
    materials: Any = None


def prepare_index_stack(stack: Stack, *, split=None, n_sub: int = 1) -> Stack:
    """Give layers their own material slots so that their index can change alone (host side).

    ``split``: ``None``, ``"all"`` or layer numbers. Without it a film and a substrate of the same material change together. ``n_sub`` cuts every
    layer into equal sublayers for :class:`Inhomogeneity`.
    """
    layout, d = np.asarray(stack.layout).copy(), stack.thickness
    materials = [m if isinstance(m, ScaledNK) else ScaledNK(m, *(jnp.zeros((), d.dtype),) * 2) for m in stack.materials]
    for j in range(stack.n_layers) if split == "all" else (split or ()):
        materials.append(materials[layout[j + 1]])
        layout[j + 1] = len(materials) - 1
    flags = stack.incoherent
    if n_sub > 1:
        layout = np.concatenate([layout[:1], np.repeat(layout[1:-1], n_sub), layout[-1:]])
        d = jnp.repeat(d / n_sub, n_sub)
        if flags and any(flags):
            raise ValueError("n_sub > 1 needs a stack without incoherent layers")
        extra = []
        for j in range(1, layout.size - 1):  # one slot per sublayer
            extra.append(materials[layout[j]])
            layout[j] = len(materials) + len(extra) - 1
        materials += extra
    return Stack(tuple(materials), jnp.asarray(layout, jnp.int32), d, flags)


def with_index_offsets(stack: Stack, dn, dk) -> Stack:
    """Set the relative errors ``(n_slots,)`` of a prepared stack. Pure."""
    materials = tuple(dataclasses.replace(m, dn=dn[i], dk=dk[i]) for i, m in enumerate(stack.materials))
    return stack.with_materials(materials)


def _draw_offsets(model, key, n_slots, dtype):
    kn, kk = jax.random.split(key)
    draw = lambda k, s: jnp.asarray(s, dtype) * jax.random.normal(k, (n_slots,), dtype)  # noqa: E731
    return draw(kn, model.sigma_n), draw(kk, model.sigma_k)


def sample_index_offsets(model, key, *, n_samples: int, n_slots: int, active=None, sample_offset=0) -> tuple[Array, Array]:
    """``(dn, dk)`` of shape ``(n_samples, n_slots)``. Slots with ``active=False`` stay 0."""
    dtype = jnp.result_type(float)
    mask = jnp.ones(n_slots, dtype) if active is None else jnp.asarray(active, dtype)
    row = lambda i: tuple(mask * x for x in _draw_offsets(model, jax.random.fold_in(key, i), n_slots, dtype))  # noqa: E731
    return jax.vmap(row)(sample_offset + jnp.arange(n_samples))


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["thickness", "index", "active", "material_ids"],
    meta_fields=["deposition_order"],
)
@dataclass(frozen=True, eq=False)
class JointErrors:
    """Thickness and index errors together, for ``monte_carlo`` with an :class:`IndexObservable`.

    ``thickness`` and ``index`` are error models or ``None``; ``active (n_slots,)`` says which slots may change.
    """

    thickness: Any
    index: Any
    active: Any
    material_ids: Any = None
    deposition_order: Any = "from_exit"

    def draw(self, key, nominal: IndexParams) -> IndexParams:
        k_d, k_n = jax.random.split(key)
        d = nominal.d
        if self.thickness is not None:
            d = draw_thickness(self.thickness, k_d, d, self.material_ids, self.deposition_order)
        n_slots, dtype = nominal.dn.shape[0], d.dtype
        active = jnp.asarray(self.active, dtype)
        out = nominal._replace(d=d)
        for i, model in enumerate(self.index if type(self.index) is tuple else (self.index,)):
            k = jax.random.fold_in(k_n, i)
            if isinstance(model, Inhomogeneity):
                out = out._replace(grad=model.sigma_grad * jax.random.normal(k, d.shape, dtype))
            elif isinstance(model, ParamOffset):
                leaves, treedef = jax.tree_util.tree_flatten(model.sigma)
                keys = jax.random.split(k, max(len(leaves), 1))
                noise = [1 + s * jax.random.normal(kk, jnp.shape(s), dtype) for s, kk in zip(leaves, keys)]
                out = out._replace(materials=treedef.unflatten(noise))  # type: ignore[attr-defined]
            elif model is not None:
                dn, dk = _draw_offsets(model, k, n_slots, dtype)
                out = out._replace(dn=out.dn + active * dn, dk=out.dk + active * dk)
        return out


@partial(jax.tree_util.register_dataclass, data_fields=["stack", "wavelengths", "angles"], meta_fields=["polarization", "n_sub"])
@dataclass(frozen=True, eq=False)
class IndexObservable:
    """``IndexParams -> Spectrum`` for a stack from :func:`prepare_index_stack` (same ``n_sub``)."""

    stack: Stack
    wavelengths: Array
    angles: Array | None = None
    polarization: str = "s"
    n_sub: int = 1

    def nominal(self) -> IndexParams:
        """The error-free part."""
        slots = len(self.stack.materials)
        d = self.stack.thickness.reshape(-1, self.n_sub).sum(1)
        zero = jnp.zeros(slots, d.dtype)
        none = jax.tree_util.tree_map(lambda x: jnp.ones(jnp.shape(x), d.dtype), tuple(m.material for m in self.stack.materials))
        return IndexParams(d, zero, zero, jnp.zeros_like(d), none)

    def __call__(self, p: IndexParams):
        dn, d = p.dn, p.d
        if self.n_sub > 1:
            position = (jnp.arange(self.n_sub) - (self.n_sub - 1) / 2) / self.n_sub
            slot = self.stack.layout[1:-1]
            dn = dn.at[slot].add((p.grad[:, None] * position).ravel())
            d = jnp.repeat(d / self.n_sub, self.n_sub)
        stack = self.stack
        if p.materials is not None:
            inner = jax.tree_util.tree_map(lambda x, f: x * f, tuple(m.material for m in stack.materials), p.materials)
            stack = stack.with_materials(dataclasses.replace(m, material=i) for m, i in zip(stack.materials, inner))
        out = spectrum(with_index_offsets(stack, dn, p.dk).with_thickness(d), self.wavelengths, self.angles, polarization=self.polarization)
        drop = lambda s: s._replace(r=None, t=None)  # noqa: E731
        return type(out)(drop(out.s), drop(out.p)) if self.polarization == "both" else drop(out)
