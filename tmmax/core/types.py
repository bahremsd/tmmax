"""Result types of the core and the static ``outputs=`` contract.

Conventions (03-DECISIONS D4): time factor ``exp(-i w t)``, ``N = n + i k`` with ``k > 0`` for
loss, Byrnes signs (``r_p = -r_s`` at normal incidence). ``r`` is referenced to the first
interface and ``t`` to the last one. Every field may carry leading batch axes.
"""

from __future__ import annotations

from typing import Any, Generic, Literal, NamedTuple, TypeVar

import jax
from jax import Array

__all__ = [
    "OUTPUT_NAMES",
    "CoreResult",
    "LayerAmplitudes",
    "PolPair",
    "Polarization",
    "Spectrum",
    "absorptance",
    "average_polarization",
    "check_outputs",
    "normalize_polarization",
    "unpolarized",
]

_X = TypeVar("_X")

Polarization = Literal["s", "p", "both", "u", "unpolarized"]

OUTPUT_NAMES = frozenset({"rt", "back", "gamma", "amplitudes", "amplitudes_back"})


class LayerAmplitudes(NamedTuple):
    """Field amplitudes inside the stack; ``N`` layers, ``N + 2`` media.

    The incident wave has amplitude 1 at the first interface. All numbers stay bounded for thick
    absorbers because every wave is referenced to the interface where it is largest.
    """

    q: Array  # (..., N+2) complex kz/k0 of every medium, decaying branch inside the stack
    v: Array | None = None  # (..., N) forward (down-going) amplitude at the TOP of each layer
    b: Array | None = None  # (..., N) backward (up-going) amplitude at the BOTTOM of each layer
    gamma: Array | None = None  # (..., N+1) reflection seen just above each interface; gamma[0] == r
    v_back: Array | None = None  # (..., N) light from the exit side: UP-going wave at the BOTTOM
    b_back: Array | None = None  # (..., N) light from the exit side: DOWN-going wave at the TOP


class CoreResult(NamedTuple):
    """One polarization. Optional fields are ``None`` unless their name is in ``outputs``."""

    r: Array | None  # (...,) complex amplitude, light from the incidence side
    t: Array | None
    R: Array  # (...,) real power fractions, always filled
    T: Array
    r_back: Array | None = None  # light from the exit side
    t_back: Array | None = None
    R_back: Array | None = None
    T_back: Array | None = None
    layers: LayerAmplitudes | None = None
    info: Any = None  # Diagnostics (CORE-11), only with return_info=True


class Spectrum(NamedTuple):
    """Public result of ``tmmax.spectrum``: ``(n_angles, n_wl)`` arrays. Use the fields by name."""

    R: Array
    T: Array
    A: Array  # 1 - R - T
    r: Array | None = None  # complex amplitudes; None for "u" and for partly coherent stacks
    t: Array | None = None


class PolPair(NamedTuple, Generic[_X]):
    """The same quantity for s and p polarization."""

    s: _X
    p: _X


def normalize_polarization(pol: str) -> Literal["s", "p", "both", "u"]:
    """Return the canonical polarization name; ``"unpolarized"`` is an alias of ``"u"``."""
    if isinstance(pol, str):
        if pol == "unpolarized":
            return "u"
        if pol in ("s", "p", "both", "u"):
            return pol  # type: ignore[return-value]
    raise ValueError(f"polarization must be 's', 'p', 'both', 'u' or 'unpolarized', got {pol!r}")


def check_outputs(outputs: frozenset[str], implemented: frozenset[str] = OUTPUT_NAMES) -> frozenset[str]:
    """Validate a static ``outputs`` set at trace time and return it.

    A ``frozenset`` is required: a ``set`` is not hashable and a tuple would compile once per order.
    """
    if not isinstance(outputs, frozenset):
        raise TypeError(f"outputs must be a frozenset of names, for example frozenset({{'rt'}}); got {outputs!r}")
    unknown = outputs - OUTPUT_NAMES
    if unknown:
        raise ValueError(f"unknown outputs {sorted(unknown)}; valid names are {sorted(OUTPUT_NAMES)}")
    missing = outputs - implemented
    if missing:
        raise NotImplementedError(f"outputs {sorted(missing)} are not available here")
    return outputs


def absorptance(res: CoreResult, *, back: bool = False) -> Array:
    """``1 - R - T`` (or the back-side pair). Meaningful for a lossless incidence medium only."""
    if back:
        return 1 - res.R_back - res.T_back  # type: ignore[operator, return-value]
    return 1 - res.R - res.T


def unpolarized(pair: PolPair) -> CoreResult:
    """Average the powers of s and p. Complex amplitudes cannot be averaged and become ``None``."""

    def mean(name):
        return jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), getattr(pair.s, name), getattr(pair.p, name))

    return CoreResult(None, None, mean("R"), mean("T"), None, None, mean("R_back"), mean("T_back"))


average_polarization = unpolarized
