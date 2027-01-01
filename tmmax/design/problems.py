"""Test problems for optimisers: plain data, no JAX. Four of them follow P. Bennet et al., J. Opt. Soc. Am. B 41, A126 (2024)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["PROBLEMS", "ProblemDef"]


class ProblemDef(NamedTuple):
    """``layers`` holds the outer media and one index per layer; ``target`` is ``(quantity, kind, value, tol)``."""

    name: str
    description: str
    wavelength: np.ndarray  # metres
    angle: np.ndarray  # radians
    layers: tuple
    bounds: tuple[float, float]  # metres
    target: tuple


def _alternating(first, second, n):
    return tuple(first if i % 2 == 0 else second for i in range(n))


_VISIBLE = np.linspace(400e-9, 700e-9, 61)
_SOLAR = np.linspace(375e-9, 750e-9, 76)
_ZERO = np.zeros(1)
_SILICON = 4.0 + 0.05j  # one constant index, so that the problem needs no table


def _mirror(name, n):
    return ProblemDef(
        name,
        f"{n} layers with n = 1.4 and 1.8 on glass: highest reflectance at 600 nm",
        np.array([600e-9]),
        _ZERO,
        (1.0, *_alternating(1.4, 1.8, n), 1.52),
        (0.0, 300e-9),
        ("R", "eq", 1.0, 0.01),
    )


def _solar(name, n):
    return ProblemDef(
        name,
        f"{n} layers with n = sqrt(2) and sqrt(3) on silicon-like material: antireflection from 375 to 750 nm",
        _SOLAR,
        _ZERO,
        (1.0, *_alternating(2**0.5, 3**0.5, n), _SILICON),
        (30e-9, 250e-9),
        ("R", "eq", 0.0, 0.01),
    )


PROBLEMS: dict[str, ProblemDef] = {
    p.name: p
    for p in (
        ProblemDef(
            "ar_8",
            "8 layers with n = 1.38 and 2.35 on glass: antireflection from 400 to 700 nm",
            _VISIBLE,
            _ZERO,
            (1.0, *_alternating(1.38, 2.35, 8), 1.52),
            (0.0, 250e-9),
            ("R", "eq", 0.0, 0.01),
        ),
        _mirror("minibragg", 10),
        _mirror("bragg", 20),
        _solar("pv_10", 10),
        _solar("pv_20", 20),
        _solar("pv_32", 32),
    )
}
