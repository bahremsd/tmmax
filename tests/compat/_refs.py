"""Shared helpers for the Byrnes compatibility tests (frozen references)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DATA_PATH = Path(__file__).with_name("data") / "compat_refs.json"
_PAYLOAD = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
PROVENANCE = _PAYLOAD["provenance"]
GROUPS = _PAYLOAD["groups"]


def group(name):
    return GROUPS[name]


def ids(name):
    return sorted(GROUPS[name])


def complex_array(pairs):
    return np.array([complex(re, im) for re, im in pairs])


def full_d_list(interior):
    return [np.inf, *interior, np.inf]


def tolerance():
    import jax

    return 1e-12 if jax.config.jax_enable_x64 else 1e-5


def unit_tolerance():
    import jax

    return 1e-12 if jax.config.jax_enable_x64 else 1e-6


def call(module, spec):
    """Call the adapter from one frozen case specification."""
    pol = spec.get("pol")
    n_list = complex_array(spec["n_list"])
    d_list = full_d_list(spec["d_list"])
    th_0 = spec["th_0"]
    if spec.get("th_0_complex"):
        th_0 = np.complex128(th_0)
    lam_vac = spec["lam_vac"]
    kind = spec["kind"]
    if kind == "coh":
        return module.coh_tmm(pol, n_list, d_list, th_0, lam_vac)
    if kind == "reverse":
        return module.coh_tmm_reverse(pol, n_list, d_list, th_0, lam_vac)
    if kind == "inc":
        return module.inc_tmm(pol, n_list, d_list, spec["c_list"], th_0, lam_vac)
    if kind == "unpol":
        return module.unpolarized_RT(n_list, d_list, th_0, lam_vac)
    raise AssertionError(f"unknown case kind {kind!r}")


def assert_rt(result, spec, tol=None):
    tol = tolerance() if tol is None else tol
    msg = f"R {float(result['R'])!r} vs Byrnes {spec['R']!r}, T {float(result['T'])!r} vs Byrnes {spec['T']!r} (tol {tol:g})"
    assert abs(float(result["R"]) - spec["R"]) <= tol, msg
    assert abs(float(result["T"]) - spec["T"]) <= tol, msg
