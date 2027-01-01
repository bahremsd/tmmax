# tests/reference — float64 oracle reference data (TEST-05)

`refs_v1.npz` and `refs_v1.json` hold frozen reflection/transmission values from
independent codes for the TEST-05 case set. The float64 NumPy oracle in
`tests/oracle/` is tested against them; `tmmax` float32/x64 and the new core are
judged against the same arrays.

## Provenance

- generated: 2026-11-15T18:57:46Z
- git HEAD: `ae2ea31e947eb755112cd068d34791e243a0780f` (dirty tracked files: False)
- nk mode: x64 (JAX_ENABLE_X64=1; database float64 -> complex128)
- tmmax baseline the cases were designed against: `dc4b904`
- versions: {'python': '3.12.15', 'numpy': '2.5.3', 'tmm': '0.2.0', 'PyMoosh': '4.0.1', 'mpmath': '1.4.1', 'jax': '0.12.0.1', 'jaxlib': '0.12.0.1'}
- tolerances: {'rtol': 1e-12, 'atol': 1e-30, 'tmm_T_abs_at_analytic_zero': 1e-14, 'clamp_im_phase': 35.0, 'mpmath_dps': 50}

Frozen R/T come only from independent judges (Byrnes `tmm` 0.2.0, PyMoosh 4.0.1,
mpmath at 50 digits), never from the oracle. Each point carries one class:

- `normal` / `incoherent`: tmm (and PyMoosh for coherent stacks) agree with the
  oracle to 1e-12 relative (1e-30 absolute); frozen from tmm.
- `analytic`: lossless total-internal-reflection points, frozen `T = 0`; R from
  tmm (tmm's `T` there is only a floor and is not used).
- `clamped`: a layer has `Im(phi) > 35`, so tmm clamps the phase; frozen from
  mpmath at 50 digits.
- `high_condition`: near grazing (incl. 89.9 deg), where every float64 judge
  (tmm, PyMoosh, oracle) agrees with mpmath only to 1e-9 relative; frozen from
  mpmath.
- `excluded`: no judge reaches 1e-9 relative of mpmath; the point is left out
  (`excluded_points`, none in v1).

Every coherent point is checked against mpmath, and generation stops if any
high-condition point exceeds 1e-9 relative.

## How to regenerate

```bash
# from the repository root, with PyMoosh 4.0.1 and mpmath installed:
JAX_ENABLE_X64=1 python tests/reference/generate.py
```

`generate.py` refuses to write `refs_v1` if any protected path
(`tests/oracle/`, `tests/reference/generate.py`, `tests/reference/cases_oracle.py`)
has uncommitted changes, and records `dirty` from those same paths. Never
overwrite v1 for a new case set; add `refs_v2`.
