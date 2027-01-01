"""Colour differences between Lab colours (pure). Their gradients are finite everywhere, also between equal colours."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from ._safe import hue_deg, hypot, safe_sqrt

__all__ = ["delta_E2000", "delta_E2000_squared", "delta_E76", "delta_E94", "delta_E_CMC"]


def _parts(Lab):
    Lab = jnp.asarray(Lab)
    return Lab[..., 0], Lab[..., 1], Lab[..., 2]


def _cos(deg):
    return jnp.cos(deg * (np.pi / 180))


def _sin(deg):
    return jnp.sin(deg * (np.pi / 180))


def delta_E76(Lab1, Lab2) -> Array:
    """Distance in Lab."""
    d = jnp.asarray(Lab1) - jnp.asarray(Lab2)
    return safe_sqrt(jnp.sum(d * d, -1))


def _lch_differences(Lab1, Lab2):
    (L1, a1, b1), (L2, a2, b2) = _parts(Lab1), _parts(Lab2)
    C1, C2 = hypot(a1, b1), hypot(a2, b2)
    dC = C1 - C2
    dH2 = jnp.maximum((a1 - a2) ** 2 + (b1 - b2) ** 2 - dC**2, 0)
    return L1, a1, b1, C1, L1 - L2, dC, dH2


def delta_E94(Lab1, Lab2, *, application: str = "graphic_arts") -> Array:
    """CIE 1994; ``Lab1`` is the reference. ``application`` is ``"graphic_arts"`` or ``"textiles"``."""
    if application not in ("graphic_arts", "textiles"):
        raise ValueError(f"application must be 'graphic_arts' or 'textiles', got {application!r}")
    kL, k1, k2 = (1.0, 0.045, 0.015) if application == "graphic_arts" else (2.0, 0.048, 0.014)
    _, _, _, C1, dL, dC, dH2 = _lch_differences(Lab1, Lab2)
    return safe_sqrt((dL / kL) ** 2 + (dC / (1 + k1 * C1)) ** 2 + dH2 / (1 + k2 * C1) ** 2)


def delta_E_CMC(Lab1, Lab2, *, l=2.0, c=1.0) -> Array:  # noqa: E741
    """CMC(l:c); ``Lab1`` is the reference."""
    L1, a1, b1, C1, dL, dC, dH2 = _lch_differences(Lab1, Lab2)
    h = hue_deg(a1, b1)
    T = jnp.where((h >= 164) & (h <= 345), 0.56 + jnp.abs(0.2 * _cos(h + 168)), 0.36 + jnp.abs(0.4 * _cos(h + 35)))
    F = safe_sqrt(C1**4 / (C1**4 + 1900))
    SL = jnp.where(L1 < 16, 0.511, 0.040975 * L1 / (1 + 0.01765 * L1))
    SC = 0.0638 * C1 / (1 + 0.0131 * C1) + 0.638
    SH = SC * (F * T + 1 - F)
    return safe_sqrt((dL / (l * SL)) ** 2 + (dC / (c * SC)) ** 2 + dH2 / SH**2)


def delta_E2000_squared(Lab1, Lab2, *, kL=1.0, kC=1.0, kH=1.0) -> Array:
    """Square of CIEDE2000: smooth at zero, so prefer it as a loss."""
    (L1, a1, b1), (L2, a2, b2) = _parts(Lab1), _parts(Lab2)
    c7 = ((hypot(a1, b1) + hypot(a2, b2)) / 2) ** 7
    G = 0.5 * (1 - safe_sqrt(c7 / (c7 + 25.0**7)))
    a1, a2 = (1 + G) * a1, (1 + G) * a2
    C1, C2 = hypot(a1, b1), hypot(a2, b2)
    h1, h2 = hue_deg(a1, b1), hue_deg(a2, b2)
    both = C1 * C2 > 0
    # Hues more than half a turn apart go the other way round. Exactly opposite hues do not; the margin is a few roundings of a hue, so that rounding
    # does not decide.
    turn = h2 - h1
    far = jnp.abs(turn) > 180 + 8 * 360 * jnp.finfo(turn.dtype).eps
    dh = jnp.where(both, jnp.where(far, turn - 360 * jnp.sign(turn), turn), 0)
    dL, dC = L2 - L1, C2 - C1
    dH = 2 * safe_sqrt(C1 * C2) * _sin(dh / 2)
    L, C = (L1 + L2) / 2, (C1 + C2) / 2
    # mean hue: halfway along the shorter arc; the plain sum when one colour is neutral
    total = h1 + h2
    h = jnp.where(both, jnp.where(far, jnp.where(total < 360, total + 360, total - 360), total) / 2, total)
    T = 1 - 0.17 * _cos(h - 30) + 0.24 * _cos(2 * h) + 0.32 * _cos(3 * h + 6) - 0.20 * _cos(4 * h - 63)
    SL = 1 + 0.015 * (L - 50) ** 2 / jnp.sqrt(20 + (L - 50) ** 2)
    SC, SH = 1 + 0.045 * C, 1 + 0.015 * C * T
    C7 = C**7
    RT = -2 * safe_sqrt(C7 / (C7 + 25.0**7)) * _sin(60 * jnp.exp(-(((h - 275) / 25) ** 2)))
    x, y, z = dL / (kL * SL), dC / (kC * SC), dH / (kH * SH)
    return x * x + y * y + z * z + RT * y * z


def delta_E2000(Lab1, Lab2, *, kL=1.0, kC=1.0, kH=1.0) -> Array:
    """CIEDE2000. The formula has small jumps where two hues are 180 degrees apart; that is part of its definition."""
    return safe_sqrt(delta_E2000_squared(Lab1, Lab2, kL=kL, kC=kC, kH=kH))


METRICS = {"dE76": delta_E76, "dE94": delta_E94, "dE2000": delta_E2000, "dECMC": delta_E_CMC}


def metric_fn(name: str):
    if name not in METRICS:
        raise ValueError(f"metric must be one of {list(METRICS)}, got {name!r}")
    return METRICS[name]
