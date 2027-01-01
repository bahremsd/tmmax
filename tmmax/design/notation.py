"""Thin-film formulas such as ``(HL)^7 H`` (host side).

``H`` is one quarter wave at the design wavelength, ``2H`` a half wave, ``0.5L`` or ``L/2`` an eighth wave, ``TiO2:58.5nm`` a physical thickness.
"""

from __future__ import annotations

import re
from typing import Collection, Literal, Mapping, NamedTuple

import jax.numpy as jnp
import numpy as np

from ..api import make_stack
from ..core.kz import normal_q
from ..materials import nk, resolve_nk
from ..stack import Stack
from ..validate import suggest

__all__ = [
    "FormulaLayers",
    "formula_to_layers",
    "formula_to_stack",
    "parse_formula",
    "quarter_waves",
    "qwot_to_thickness",
    "stack_to_formula",
]

_UNITS = {"nm": 1e-9, "um": 1e-6, "µm": 1e-6, "mm": 1e-3, "m": 1.0, "A": 1e-10}
_NUMBER = re.compile(r"\d+(\.\d*)?([eE][-+]?\d+)?|\.\d+([eE][-+]?\d+)?")
_NAME = re.compile(r"[^\W\d]\w*")


class FormulaLayers(NamedTuple):
    """Layers in the order they were written."""

    symbols: tuple[str, ...]
    coefficients: np.ndarray  # quarter waves, or metres where ``physical``
    physical: np.ndarray


class _Parser:
    def __init__(self, text, symbols):
        self.text, self.pos = text, 0
        self.symbols = None if symbols is None else sorted(symbols, key=len, reverse=True)

    def fail(self, message, at=None):
        at = self.pos if at is None else at
        raise ValueError(f"{message} at column {at + 1}:\n  {self.text}\n  {' ' * at}^")

    def skip(self):
        while self.pos < len(self.text) and (self.text[self.pos].isspace() or self.text[self.pos] in "|,"):
            self.pos += 1

    def match(self, pattern):
        found = pattern.match(self.text, self.pos)
        if found:
            self.pos = found.end()
            return found[0]
        return None

    def items(self, closing=None):
        out = []
        while True:
            self.skip()
            if self.pos >= len(self.text):
                if closing:
                    self.fail(f"missing {closing!r}")
                return out
            char = self.text[self.pos]
            if char in ")]":
                if char != closing:
                    self.fail(f"unexpected {char!r}")
                self.pos += 1
                return out
            out += self.item(char)

    def item(self, char):
        if char in "([":
            start = self.pos
            self.pos += 1
            inside = self.items(")" if char == "(" else "]")
            if not inside:
                self.fail("empty group", start)
            return inside * self.power()
        coefficient = self.match(_NUMBER)
        self.skip()
        if coefficient is not None and self.pos < len(self.text) and self.text[self.pos] in "([":
            self.fail("write the repetition behind the group, for example (HL)^3")
        name = self.name()
        if self.text[self.pos : self.pos + 1] == ":":
            if coefficient is not None:
                self.fail("a physical layer has no factor in front")
            self.pos += 1
            self.skip()
            number = self.match(_NUMBER)
            if number is None:
                self.fail("expected a thickness such as 58.5nm")
            self.skip()
            unit = self.match(_NAME)
            if unit not in _UNITS:
                self.fail(f"expected a unit out of {list(_UNITS)}")
            return [(name, float(number) * _UNITS[unit], True)]
        value = 1.0 if coefficient is None else float(coefficient)
        if self.text[self.pos : self.pos + 1] == "/":
            self.pos += 1
            divisor = self.match(_NUMBER)
            if divisor is None or float(divisor) == 0:
                self.fail("expected a number behind '/'")
            value /= float(divisor)
        return [(name, value, False)] * self.power()

    def name(self):
        if self.symbols is not None:
            for symbol in self.symbols:
                if self.text.startswith(symbol, self.pos):
                    self.pos += len(symbol)
                    return symbol
            word = _NAME.match(self.text, self.pos)
            self.fail(f"unknown material symbol {word[0] if word else self.text[self.pos]!r}{suggest(word[0], self.symbols) if word else ''}")
        named = re.compile(r"[^\W\d]\w*(?=\s*:)")
        word = self.match(named) or self.match(re.compile(r"[^\W\d]"))
        if word is None:
            self.fail(f"unexpected {self.text[self.pos]!r}" if self.pos < len(self.text) else "expected a material symbol")
        return word

    def power(self):
        self.skip()
        for sign in ("**", "^", "×", "*"):
            if self.text.startswith(sign, self.pos):
                self.pos += len(sign)
                self.skip()
                n = self.match(re.compile(r"\d+"))
                if n is None or int(n) < 1:
                    self.fail("the repetition must be a whole number of at least 1")
                return int(n)
        return 1


def parse_formula(formula: str, *, symbols: Collection[str] | None = None) -> FormulaLayers:
    """Expand a formula into its layers, in the written order.

    Groups in ``()`` or ``[]`` repeat with ``^n``, ``**n`` or ``×n``. Without ``symbols`` every letter is one material, so ``HLHLH`` needs no spaces;
    with ``symbols`` longer names such as ``TiO2`` are allowed.
    """
    items = _Parser(formula, symbols).items()
    if not items:
        raise ValueError("the formula is empty")
    names, values, physical = zip(*items)
    return FormulaLayers(tuple(names), np.array(values, float), np.array(physical, bool))


def qwot_to_thickness(coefficients, wavelength0, q_re):
    """Physical thickness of ``coefficients`` quarter waves; ``q_re = Re(sqrt(N^2 - xi^2))``."""
    return coefficients * wavelength0 / (4 * q_re)


def _q_real(material, wavelength0, xi):
    return float(jnp.real(normal_q(nk(material, jnp.asarray(wavelength0, float))[None], jnp.asarray(xi))[0]))


def formula_to_stack(
    formula: str,
    *,
    symbols: Mapping,
    wavelength0: float,
    incident,
    substrate,
    written_from: Literal["incident", "substrate"],
    angle: float = 0.0,
    merge_adjacent: bool = False,
    database=None,
) -> Stack:
    """Build a :class:`~tmmax.Stack` from a formula.

    Arguments
    ---------
    symbols:
        ``{"H": "TiO2", "L": 1.46}``: names, numbers or materials.
    wavelength0:
        Design wavelength in metres.
    written_from:
        The side where the formula starts. Papers use both, and a wrong guess turns the design around, so there is no default.
    angle:
        Design angle in the incidence medium, radians; quarter waves are then counted along the tilted ray.
    merge_adjacent:
        Join neighbouring layers of the same symbol.
    """
    if written_from not in ("incident", "substrate"):
        raise ValueError(f"written_from must be 'incident' or 'substrate', got {written_from!r}")
    layers = parse_formula(formula, symbols=symbols.keys())
    order = slice(None, None, -1 if written_from == "substrate" else 1)
    names, c, physical = layers.symbols[order], layers.coefficients[order], layers.physical[order]
    probe = make_stack([incident, *symbols.values(), substrate], [1e-9] * len(symbols), database=database)
    index = dict(zip(symbols, np.asarray(probe.layout)[1:-1]))
    n0 = complex(nk(probe.materials[int(probe.layout[0])], jnp.asarray(wavelength0, float)))
    xi = n0.real * np.sin(angle)
    q = {s: _q_real(probe.materials[index[s]], wavelength0, xi) for s in set(names)}
    d = np.array([v if p else qwot_to_thickness(v, wavelength0, q[s]) for s, v, p in zip(names, c, physical)])
    if merge_adjacent:
        starts = [i for i in range(len(names)) if i == 0 or names[i] != names[i - 1]]
        d, names = np.add.reduceat(d, starts), [names[i] for i in starts]
    layout = [int(probe.layout[0]), *(index[s] for s in names), int(probe.layout[-1])]
    used = sorted(set(int(i) for i in layout), key=[int(i) for i in layout].index)
    return Stack(
        tuple(probe.materials[i] for i in used),
        jnp.asarray([used.index(int(i)) for i in layout], jnp.int32),
        jnp.asarray(d, float),
        (),
    )


def formula_to_layers(
    formula: str,
    *,
    symbols: Mapping[str, str],
    wavelength0,
    incident: str,
    substrate: str,
    written_from,
    angle=0.0,
    merge_adjacent=False,
) -> tuple[list[str], jnp.ndarray]:
    """``(material_list, thickness_list)`` for the 1.x function ``tmm()``; materials must be names."""
    if not all(isinstance(m, str) for m in (*symbols.values(), incident, substrate)):
        raise TypeError("tmm() takes database names only; use formula_to_stack for numbers and models")
    stack = formula_to_stack(
        formula,
        symbols=symbols,
        wavelength0=wavelength0,
        incident=incident,
        substrate=substrate,
        written_from=written_from,
        angle=angle,
        merge_adjacent=merge_adjacent,
    )
    names = [m.meta.name for m in stack.materials]
    return [names[i] for i in np.asarray(stack.layout)], stack.thickness


def quarter_waves(stack: Stack, wavelength0, *, angle=0.0) -> np.ndarray:
    """Thickness of every layer in quarter waves at ``wavelength0``."""
    index = resolve_nk(stack.materials, stack.layout, jnp.atleast_1d(jnp.asarray(wavelength0, float)))[0]
    xi = jnp.real(index[0]) * jnp.sin(jnp.asarray(angle, float))
    q = np.asarray(jnp.real(normal_q(index, xi)), float)[1:-1]
    return 4 * q * np.asarray(stack.thickness, float) / float(wavelength0)


def _periods(tokens):
    """Write repeated groups as ``(...)^n``, longest gain first at every position."""
    out, i = [], 0
    while i < len(tokens):
        best = (0, 1, 1)
        for size in range(1, (len(tokens) - i) // 2 + 1):
            block, n = tokens[i : i + size], 1
            while tokens[i + n * size : i + (n + 1) * size] == block:
                n += 1
            best = max(best, (size * (n - 1), size, n) if n > 1 else best)
        gain, size, n = best
        if gain >= 2 or (gain and size == 1):
            inner = " ".join(_periods(tokens[i : i + size])) if size > 1 else tokens[i]
            out.append(f"({inner})^{n}")
            i += size * n
        else:
            out.append(tokens[i])
            i += 1
    return out


def stack_to_formula(
    stack: Stack,
    *,
    symbols: Mapping[int, str] | None = None,
    wavelength0,
    angle=0.0,
    digits: int = 3,
    detect_periods: bool = True,
    written_from="incident",
) -> str:
    """The formula of a stack. ``symbols`` maps material numbers (``stack.layout``) to letters; the default is A, B, C, ..."""
    layout = np.asarray(stack.layout)[1:-1].tolist()
    order = sorted(set(layout), key=layout.index)
    names = dict(symbols or {m: "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i] for i, m in enumerate(order)})
    missing = [m for m in order if m not in names]
    if missing:
        raise ValueError(f"no symbol for material numbers {missing}")
    c = quarter_waves(stack, wavelength0, angle=angle)
    tokens = []
    for m, value in zip(layout, c):
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
        tokens.append(names[m] if text == "1" else f"{text}{names[m]}")
    if written_from == "substrate":
        tokens = tokens[::-1]
    elif written_from != "incident":
        raise ValueError(f"written_from must be 'incident' or 'substrate', got {written_from!r}")
    return " ".join(_periods(tokens) if detect_periods else tokens)
