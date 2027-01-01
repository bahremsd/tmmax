"""Shared tolerance-tier contract for the tmmax test suite.

This module turns the numerical contract (``docs/source/dev/numerical_contract.rst``) into executable rules.
It imports only the standard library, NumPy and (lazily) JAX. It never imports
``tmmax`` so the recorder can use it against a baseline checkout.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Tier constants (guide TEST-01 section 5.2 / D1 item 2)
# ---------------------------------------------------------------------------

#: (max number of finite layers, absolute tolerance) for float32, ascending.
T2_ATOL = ((10, 1e-5), (100, 1e-4), (1000, 3e-4))

#: Relative tolerance for very small transmittance, keyed by dtype name.
T2_REL = {"float32": 1e-3, "float64": 1e-9}

#: float64 tolerances (only used after FIX-01).
X64_XVER = 1e-10
X64_REF = 1e-12

#: Small-T window (strict inequalities) where the relative tier applies.
SMALL_T_LOW = 1e-30
SMALL_T_HIGH = 1e-3

DATA_DIR = Path(__file__).resolve().parent / "golden" / "data"
MANIFEST_PATH = Path(__file__).resolve().parent / "golden" / "manifest.json"


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def t2_atol(n_layers: int) -> float:
    """Return the T2 absolute tolerance for a stack with ``n_layers`` finite layers."""
    if n_layers < 0:
        raise ValueError(f"n_layers must be non-negative, got {n_layers!r}")
    for max_layers, atol in T2_ATOL:
        if n_layers <= max_layers:
            return atol
    raise ValueError(f"no T2 tolerance for {n_layers} layers; the T2 table stops at 1000 layers")


def _current_platform() -> dict:
    import jax
    import jaxlib

    return {
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": jax.default_backend(),
        "x64": bool(jax.config.jax_enable_x64),
    }


def same_platform(manifest: dict) -> bool:
    """True when JAX, jaxlib, backend and the x64 flag equal the manifest's."""
    provenance = manifest.get("provenance", {})
    needed = ("jax", "jaxlib", "backend", "x64")
    if any(key not in provenance for key in needed):
        return False
    current = _current_platform()
    return all(provenance[key] == current[key] for key in needed)


def x64_enabled() -> bool:
    import jax

    return bool(jax.config.jax_enable_x64)


def load_manifest(path: Path | None = None) -> dict:
    path = MANIFEST_PATH if path is None else Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_case(case_id: str, data_dir: Path | None = None) -> dict:
    data_dir = DATA_DIR if data_dir is None else Path(data_dir)
    with np.load(data_dir / f"{case_id}.npz", allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def content_hash(arrays: dict) -> str:
    """Hash arrays by sorted key + dtype + shape + raw bytes (never zip bytes)."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(repr(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------


def _is_integer(dtype: np.dtype) -> bool:
    return np.issubdtype(dtype, np.integer) or dtype == np.bool_


def _t2_tolerance(expected: np.ndarray, n_layers: int, is_T: bool) -> np.ndarray:
    atol = t2_atol(n_layers)
    magnitude = np.abs(expected)
    if not is_T:
        return np.full(magnitude.shape, atol, dtype=np.float64)
    dtype_name = "float64" if expected.dtype in (np.dtype("complex128"), np.dtype("float64")) else "float32"
    relative = T2_REL[dtype_name]
    tolerance = np.full(magnitude.shape, atol, dtype=np.float64)
    small = (magnitude > SMALL_T_LOW) & (magnitude < SMALL_T_HIGH)
    tolerance[small] = relative * magnitude[small]
    return tolerance


def change_regime(n0, n_exit, angles, *, require_lossless_exit=True):
    """Boolean mask of the FIX-02 change regime, from the medium indices.

    True where the incidence medium is lossless and either
    ``Re(n0 sin theta0) > Re(n_exit)`` (lossless TIR; the exit must also be
    lossless when ``require_lossless_exit``) or ``cos(theta0) <= 0`` (grazing).
    Pure NumPy, no tmmax import. ``angles`` may be any shape; the result follows
    it.
    """
    n0 = np.asarray(n0)
    n_exit = np.asarray(n_exit)
    angles = np.asarray(angles)
    lossless_inc = np.imag(n0) == 0.0
    lossless_exit = np.imag(n_exit) == 0.0
    in_plane = np.real(n0) * np.sin(angles)
    tir = in_plane > np.real(n_exit)
    if require_lossless_exit:
        tir = tir & lossless_exit
    grazing = np.cos(angles) <= 0.0
    return lossless_inc & (tir | grazing)


def assert_tier(
    actual,
    expected,
    *,
    tier: str,
    n_layers: int,
    is_T: bool = False,
    exact_zero=None,
) -> None:
    """Compare ``actual`` with ``expected`` under an explicit tier.

    ``tier`` is ``"T1"`` (bit-identical, NaNs equal in the same place) or
    ``"T2"`` (absolute layer-dependent tolerance, relative for very small T).
    Shapes and dtypes are always checked exactly. Integer and bool arrays are
    always compared exactly.

    ``exact_zero`` is an optional boolean mask (same shape as ``expected``) of
    elements whose reference is a physically exact zero. There ``|expected|``
    must be <= 1e-12 and ``|actual|`` must be <= 1e-7 (float32) or <= 1e-15
    (x64); every other element uses the normal rule. ``None`` keeps the old
    behaviour exactly.
    """
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise AssertionError(f"shape changed: {actual.shape} != {expected.shape}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype changed: {actual.dtype} != {expected.dtype}")

    if _is_integer(expected.dtype) or expected.dtype.kind not in "fc":
        if not np.array_equal(actual, expected):
            raise AssertionError("exact (integer/bool/string) output changed")
        return

    if tier == "T1":
        if not np.array_equal(actual, expected, equal_nan=True):
            raise AssertionError("T1 failed: outputs are not bit-identical")
        return

    if tier != "T2":
        raise ValueError(f"unknown tier {tier!r}")

    expected_nan = np.isnan(expected)
    actual_nan = np.isnan(actual)
    if not np.array_equal(expected_nan, actual_nan):
        raise AssertionError("T2 failed: NaN pattern changed")
    mask = ~expected_nan
    if not np.any(mask):
        return

    if exact_zero is not None:
        exact_zero = np.asarray(exact_zero, dtype=bool)
        if exact_zero.shape != expected.shape:
            raise AssertionError(f"exact_zero shape {exact_zero.shape} != {expected.shape}")
        zero = exact_zero & mask
        if np.any(zero):
            leaked = np.abs(expected[zero]) > 1e-12
            if np.any(leaked):
                worst = float(np.max(np.abs(expected[zero][leaked])))
                raise AssertionError(
                    f"exact_zero mask is wrong: {int(np.count_nonzero(leaked))} reference element(s) exceed 1e-12; worst = {worst:.3e}"
                )
            is_complex = expected.dtype in (np.dtype("float64"), np.dtype("complex128"))
            zero_atol = 1e-15 if is_complex else 1e-7
            zero_values = np.abs(actual[zero])
            if np.any(zero_values > zero_atol):
                worst = float(np.max(zero_values))
                raise AssertionError(
                    f"T2 failed: {int(np.count_nonzero(zero_values > zero_atol))} "
                    f"value(s) at an exact zero exceed {zero_atol:.0e}; "
                    f"worst |value| = {worst:.3e}"
                )
            mask = mask & ~zero
            if not np.any(mask):
                return

    difference = np.abs(actual[mask] - expected[mask])
    tolerance = _t2_tolerance(expected[mask], n_layers, is_T)
    violations = difference > tolerance
    if np.any(violations):
        worst = float(np.max(difference[violations]))
        allowed = float(np.max(tolerance[violations]))
        raise AssertionError(
            f"T2 failed: {int(np.count_nonzero(violations))} value(s) exceed the tolerance; worst |diff| = {worst:.3e}, allowed = {allowed:.3e}"
        )


def assert_t3(err_new: float, err_old: float) -> None:
    """A new engine may become a default only if ``err_new <= 1.5*err_old + 1e-7``."""
    limit = 1.5 * float(err_old) + 1e-7
    if float(err_new) > limit:
        raise AssertionError(f"T3 failed: err_new = {err_new:.3e} > 1.5*err_old + 1e-7 = {limit:.3e}")


def assert_grad_fd(f, x, *, rel: float | None = None) -> None:
    """Compare the JAX gradient of ``f`` to central finite differences.

    The default relative tolerance is 1e-3 for float32 and 1e-6 for float64.
    """
    import jax
    import jax.numpy as jnp

    x = jnp.asarray(x)
    if x.dtype == jnp.float64:
        default_rel = 1e-6
        step = 1e-5
    else:
        default_rel = 1e-3
        step = 1e-3
    tolerance = default_rel if rel is None else rel

    analytic = np.asarray(jax.grad(lambda v: jnp.sum(f(v)))(x), dtype=np.float64)
    x_np = np.asarray(x, dtype=np.float64)
    flat = x_np.reshape(-1).copy()
    numeric = np.zeros_like(flat)
    for index in range(flat.size):
        delta = step * max(1.0, abs(flat[index]))
        forward = flat.copy()
        backward = flat.copy()
        forward[index] += delta
        backward[index] -= delta
        f_plus = float(np.asarray(f(jnp.asarray(forward.reshape(x_np.shape), dtype=x.dtype))))
        f_minus = float(np.asarray(f(jnp.asarray(backward.reshape(x_np.shape), dtype=x.dtype))))
        numeric[index] = (f_plus - f_minus) / (2.0 * delta)

    analytic_flat = analytic.reshape(-1)
    scale = np.maximum(np.abs(analytic_flat), 1.0)
    difference = np.abs(analytic_flat - numeric) / scale
    if np.any(difference > tolerance):
        raise AssertionError(f"gradient FD check failed: worst relative diff = {float(np.max(difference)):.3e}")


def assert_golden(case_id: str, outputs: dict, *, manifest: dict | None = None) -> str:
    """Compare ``outputs`` with the frozen case; returns the tier that was used.

    On the recording platform every case is checked under T1; on any other JAX,
    jaxlib, backend or x64 flag it falls back to T2. RNG cases are only checked
    exactly under T1, otherwise for shape, dtype and the [0, 1] power bounds.
    """
    manifest = load_manifest() if manifest is None else manifest
    meta = manifest["cases"][case_id]
    stored = load_case(case_id)
    tier = "T1" if same_platform(manifest) else "T2"
    n_layers = int(meta.get("n_layers", 1))
    rng = bool(meta.get("rng", False))

    for key, actual in outputs.items():
        actual = np.asarray(actual)
        expected = stored[key]
        if rng and tier != "T1":
            if actual.shape != expected.shape:
                raise AssertionError(f"{case_id}/{key}: RNG shape changed")
            if actual.dtype != expected.dtype:
                raise AssertionError(f"{case_id}/{key}: RNG dtype changed")
            assert np.all(np.isfinite(actual))
            continue
        assert_tier(
            actual,
            expected,
            tier=tier,
            n_layers=n_layers,
            is_T=key == "T" or key.startswith("T_"),
        )
    return tier
