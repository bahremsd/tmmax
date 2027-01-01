"""Classic starting designs (host side). Materials are names, numbers or material objects; wavelengths in metres, angles in radians."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..api import make_stack
from ..materials import nk
from ..stack import Stack
from .notation import formula_to_stack

__all__ = [
    "DesignSpec",
    "beam_splitter_start",
    "chirped_mirror",
    "double_chirped_mirror",
    "edge_filter",
    "fabry_perot",
    "gti",
    "macneille_polarizer",
    "quarter_half_quarter",
    "quarter_wave_mirror",
    "single_layer_ar",
    "v_coat",
]


class DesignSpec(NamedTuple):
    """Pass ``.stack`` to jitted functions."""

    stack: Stack
    formula: str
    notes: str


def _index(material, wavelength0) -> complex:
    m = make_stack([material, 1.0], []).materials[0]
    return complex(nk(m, jnp.asarray(wavelength0, float)))


def _build(formula, wavelength0, symbols, incident, substrate, notes, angle=0.0):
    stack = formula_to_stack(
        formula, symbols=symbols, wavelength0=wavelength0, incident=incident, substrate=substrate, written_from="incident", angle=angle
    )
    return DesignSpec(stack, formula, notes)


def single_layer_ar(wavelength0, *, material, incident="Air", substrate) -> DesignSpec:
    """One quarter wave. The reflectance vanishes for ``n = sqrt(n_incident n_substrate)``."""
    n0, n1, ns = (_index(m, wavelength0).real for m in (incident, material, substrate))
    R = ((n1**2 - n0 * ns) / (n1**2 + n0 * ns)) ** 2
    return _build("L", wavelength0, {"L": material}, incident, substrate, f"R = {R:.4%} at the design wavelength")


def v_coat(wavelength0, *, high, low, incident="Air", substrate) -> DesignSpec:
    """Two layers, low index outside, with zero reflectance at one wavelength."""
    n0, nl, nh, ns = (_index(m, wavelength0).real for m in (incident, low, high, substrate))
    a = (ns - n0) * (nh**2 - n0 * ns) * nl**2 / ((nl**2 * ns - n0 * nh**2) * (n0 * ns - nl**2))
    b = (ns - n0) * (n0 * ns - nl**2) * nh**2 / ((nl**2 * ns - n0 * nh**2) * (nh**2 - n0 * ns))
    if not (a > 0 and b > 0):
        raise ValueError(f"no V-coat exists for n = {n0:.3f} | {nl:.3f} | {nh:.3f} | {ns:.3f}; choose another pair of materials")
    best = None
    for s1 in (1, -1):  # signs of the two tangents
        t_low, t_high = s1 * np.sqrt(a), np.sqrt(b)
        for t2 in (t_high, -t_high):
            d1, d2 = np.arctan(t_low) % np.pi, np.arctan(t2) % np.pi
            m = np.eye(2, dtype=complex)
            for n, phase in ((nl, d1), (nh, d2)):
                m = m @ np.array([[np.cos(phase), -1j * np.sin(phase) / n], [-1j * n * np.sin(phase), np.cos(phase)]])
            e, h = m @ np.array([1, ns])
            R = abs((n0 * e - h) / (n0 * e + h)) ** 2
            if best is None or (R < 1e-12 and (best[0] >= 1e-12 or d1 / nl + d2 / nh < best[1])) or (best[0] >= 1e-12 and R < best[0]):
                best = R, d1 / nl + d2 / nh, d1, d2
    c1, c2 = 2 * best[2] / np.pi, 2 * best[3] / np.pi
    return _build(f"{c1:.12g}L {c2:.12g}H", wavelength0, {"L": low, "H": high}, incident, substrate, "zero reflectance at one wavelength")


def quarter_half_quarter(wavelength0, *, outer, middle, inner, incident="Air", substrate) -> DesignSpec:
    """The classic three-layer broadband antireflection coating ``L 2H M``."""
    return _build("L 2H M", wavelength0, {"L": outer, "H": middle, "M": inner}, incident, substrate, "start for a broadband AR coating")


def quarter_wave_mirror(pairs: int, wavelength0, *, high, low, incident="Air", substrate, end="H", angle=0.0) -> DesignSpec:
    """``(HL)^pairs H``; ``end="L"`` leaves the last H out."""
    if end not in ("H", "L"):
        raise ValueError(f"end must be 'H' or 'L', got {end!r}")
    nh, nl, n0, ns = (_index(m, wavelength0).real for m in (high, low, incident, substrate))
    Y = (nh / nl) ** (2 * pairs) * (nh**2 / ns if end == "H" else ns)
    R = ((n0 - Y) / (n0 + Y)) ** 2
    half = 2 / np.pi * np.arcsin(abs(nh - nl) / (nh + nl))
    note = f"R = {R:.4%} at normal incidence; high reflectance from {wavelength0 / (1 + half) * 1e9:.0f} to {wavelength0 / (1 - half) * 1e9:.0f} nm"
    return _build(f"(HL)^{pairs}" + (" H" if end == "H" else ""), wavelength0, {"H": high, "L": low}, incident, substrate, note, angle)


def edge_filter(kind: str, periods: int, wavelength0, *, high, low, incident="Air", substrate, angle=0.0) -> DesignSpec:
    """``wavelength0`` is the centre of the blocked band. ``"longpass"`` has its smooth pass band above it, ``"shortpass"`` below."""
    if kind not in ("longpass", "shortpass"):
        raise ValueError(f"kind must be 'longpass' or 'shortpass', got {kind!r}")
    formula = f"(0.5H L 0.5H)^{periods}" if kind == "longpass" else f"(0.5L H 0.5L)^{periods}"
    return _build(formula, wavelength0, {"H": high, "L": low}, incident, substrate, f"{kind}, start for refinement", angle)


def fabry_perot(
    wavelength0, *, mirror_pairs: int, cavity_order: int = 1, cavities: int = 1, high, low, incident="Air", substrate, angle=0.0
) -> DesignSpec:
    """Bandpass filter with low-index cavities, ``(HL)^p H 2mL H (LH)^p``, joined by one L."""
    one = f"(HL)^{mirror_pairs} H {2 * cavity_order}L H (LH)^{mirror_pairs}"
    formula = " L ".join([one] * cavities)
    return _build(formula, wavelength0, {"H": high, "L": low}, incident, substrate, "bandpass at the design wavelength", angle)


def macneille_polarizer(wavelength0, *, high, low, glass, pairs: int) -> DesignSpec:
    """Polarizing cube: every interface between H and L is at Brewster's angle. The angle inside the glass is in ``notes``."""
    nh, nl, ng = (_index(m, wavelength0).real for m in (high, low, glass))
    s = nh * nl / np.hypot(nh, nl) / ng
    if s >= 1:
        raise ValueError(f"the glass index must be above {nh * nl / np.hypot(nh, nl):.3f} for these materials")
    theta = float(np.arcsin(s))
    out = _build(f"(0.5H L 0.5H)^{pairs}", wavelength0, {"H": high, "L": low}, glass, glass, "", theta)
    return out._replace(notes=f"angle in the glass: {theta:.6f} rad = {np.rad2deg(theta):.2f} deg; p passes, s is reflected")


def beam_splitter_start(wavelength0, *, high, low, glass, incident=None, angle=np.pi / 4) -> DesignSpec:
    """A few layers near 50 % reflectance at ``angle``: a start for :func:`refine`, not a finished design."""
    return _build("H L H", wavelength0, {"H": high, "L": low}, glass if incident is None else incident, glass, "start, optimise it", angle)


def _pairs(high, low, centres, duty, incident, substrate, notes):
    """H, L pairs that are half a wave thick at ``centres``; ``duty`` is the share of the optical thickness in H."""
    layers, d = [], []
    for wl, share in zip(centres, duty):
        layers += [high, low]
        d += [share * wl / 2 / _index(high, wl).real, (1 - share) * wl / 2 / _index(low, wl).real]
    return DesignSpec(make_stack([incident, *layers, substrate], d), "", notes)


def _centres(wl_start, wl_stop, n, profile):
    if profile == "linear_wavenumber":
        return 1 / np.linspace(1 / wl_start, 1 / wl_stop, n)
    if profile == "linear_wavelength":
        return np.linspace(wl_start, wl_stop, n)
    raise ValueError(f"profile must be 'linear_wavenumber' or 'linear_wavelength', got {profile!r}")


def chirped_mirror(high, low, wl_start, wl_stop, n_pairs: int, *, profile="linear_wavenumber", incident="Air", substrate) -> DesignSpec:
    """The Bragg wavelength runs from ``wl_start`` outside to ``wl_stop`` at the substrate.

    With ``wl_start < wl_stop`` long waves travel deeper: their delay is larger and the GDD is negative.
    """
    centres = _centres(wl_start, wl_stop, n_pairs, profile)
    return _pairs(high, low, centres, np.full(n_pairs, 0.5), incident, substrate, "chirped mirror, refine it against a GDD target")


def double_chirped_mirror(
    high, low, wl_start, wl_stop, n_pairs: int, *, duty_start=0.1, n_apod: int = 10, profile="linear_wavenumber", incident="Air", substrate
) -> DesignSpec:
    """A chirped mirror whose first ``n_apod`` pairs also fade in the high-index share from ``duty_start`` to one half, which smooths the GDD."""
    centres = _centres(wl_start, wl_stop, n_pairs, profile)
    duty = np.clip(duty_start + (0.5 - duty_start) * np.arange(n_pairs) / max(n_apod, 1), None, 0.5)
    return _pairs(high, low, centres, duty, incident, substrate, "double-chirped mirror, refine it against a GDD target")


def gti(high, low, wavelength0, *, front_pairs: int, spacer_halfwaves: int, back_pairs: int, incident="Air", substrate) -> DesignSpec:
    """Gires-Tournois mirror: a weak front mirror, a spacer and a strong back mirror."""
    formula = f"(HL)^{front_pairs} {2 * spacer_halfwaves}H (LH)^{back_pairs}" if front_pairs else f"{2 * spacer_halfwaves}L (HL)^{back_pairs} H"
    return _build(formula, wavelength0, {"H": high, "L": low}, incident, substrate, "Gires-Tournois interferometer")
