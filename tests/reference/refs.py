"""Load and compare the frozen TEST-05 float64 oracle reference data.

``refs_v1.npz`` holds ``<id>/nk``, ``<id>/d``, ``<id>/R``, ``<id>/T`` (plus
``<id>/R_mp``, ``<id>/T_mp`` for the mpmath-checked hard cases); ``refs_v1.json``
holds per-case judges, point tags and provenance. Frozen R/T come only from
independent codes (Byrnes ``tmm``, PyMoosh, mpmath), never from the oracle.

``load_refs()`` is the public entry point for TEST-04 ``known_bug`` cases and the
TEST-09 accuracy page: compare against the reference, never against old outputs.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
NPZ_PATH = HERE / "refs_v1.npz"
JSON_PATH = HERE / "refs_v1.json"

RTOL = 1e-12
ATOL = 1e-30


class RefData(NamedTuple):
    """One frozen reference case (arrays are float64/complex128)."""

    id: str
    nk: np.ndarray  # (n_media, n_wl) complex128
    d: np.ndarray  # (n_layers,) metres
    wl: np.ndarray  # (n_wl,) metres
    theta: np.ndarray  # (n_ang,) radians
    pol: str  # "s" | "p"
    incoherent: np.ndarray | None  # (n_layers,) bool
    R: np.ndarray  # (n_ang, n_wl), NaN where excluded
    T: np.ndarray  # (n_ang, n_wl), NaN where excluded
    tags: dict  # "<i>_<j>" -> "normal" | "analytic" | "clamped" | ...
    meta: dict  # the per-case provenance JSON

    def tag_mask(self, *names) -> np.ndarray:
        """Boolean mask of the points whose tag is in ``names``."""
        mask = np.zeros(self.R.shape, dtype=bool)
        for key, tag in self.tags.items():
            if tag in names:
                i, j = (int(part) for part in key.split("_"))
                mask[i, j] = True
        return mask

    def accepted_mask(self) -> np.ndarray:
        """Points that carry a frozen R and T (excluded points are NaN)."""
        return np.isfinite(self.R) & np.isfinite(self.T)


def load_provenance() -> dict:
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_refs() -> dict[str, RefData]:
    """Return ``{case_id: RefData}`` for every frozen case."""
    provenance = load_provenance()
    out: dict[str, RefData] = {}
    with np.load(NPZ_PATH, allow_pickle=False) as handle:
        for case_id, meta in provenance["cases"].items():
            flags = meta.get("incoherent")
            out[case_id] = RefData(
                id=case_id,
                nk=np.array(handle[f"{case_id}/nk"], dtype=np.complex128),
                d=np.array(handle[f"{case_id}/d"], dtype=np.float64),
                wl=np.asarray(meta["wavelengths_m"], dtype=np.float64),
                theta=np.asarray(meta["angles_rad"], dtype=np.float64),
                pol=meta["polarization"],
                incoherent=None if flags is None else np.asarray(flags, dtype=bool),
                R=np.array(handle[f"{case_id}/R"], dtype=np.float64),
                T=np.array(handle[f"{case_id}/T"], dtype=np.float64),
                tags=dict(meta["point_tags"]),
                meta=meta,
            )
    return out


def assert_close(actual, expected, *, rtol=RTOL, atol=ATOL, mask=None) -> None:
    """Compare with the reference rule: relative above ``atol``, absolute below."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        raise AssertionError(f"shape changed: {actual.shape} != {expected.shape}")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        actual = actual[mask]
        expected = expected[mask]
    if not np.all(np.isfinite(actual)):
        raise AssertionError("actual values are not finite")
    scale = np.abs(expected)
    tolerance = np.where(scale > atol, rtol * scale, atol)
    bad = np.abs(actual - expected) > tolerance
    if np.any(bad):
        worst = float(np.max(np.abs(actual - expected)[bad]))
        raise AssertionError(f"{int(np.count_nonzero(bad))} value(s) exceed rtol={rtol:g} / atol={atol:g}; worst |diff| = {worst:.3e}")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
