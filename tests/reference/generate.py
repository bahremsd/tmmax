"""Dev-only generator for the TEST-05 float64 oracle reference data.

Never imported by the tests (cases live in ``tests/reference/cases_oracle.py``)
and never run in CI. It exports each case's ``nk`` from ``tmmax``, queries the
independent judges (Byrnes ``tmm`` 0.2.0, PyMoosh 4.0.1, mpmath at 50 digits)
and writes ``refs_v1.npz`` / ``refs_v1.json`` / ``README.md`` with provenance.

Every point is classified and frozen from independent codes only (never the
oracle):

- ``normal`` / ``incoherent``: tmm (and PyMoosh for coherent) agree with the
  oracle to 1e-12 relative (1e-30 absolute); frozen from tmm.
- ``analytic``: lossless exit with ``xi^2 > Re(eps_exit)`` -> frozen ``T = 0``;
  ``R`` from tmm (tmm's ``T`` only bounded at 1e-14 absolute).
- ``clamped``: a layer has ``Im(phi) > 35`` (tmm clamps the phase); frozen from
  mpmath.
- ``high_condition``: every float64 judge (tmm, PyMoosh, oracle) agrees with
  mpmath to 1e-9 relative but not 1e-12 (near grazing, 89.9 deg); frozen from
  mpmath.
- ``excluded``: no judge reaches 1e-9 relative of mpmath; the point is left out
  (none in v1).

Every coherent point is checked against mpmath; the 1e-9 high-condition bar is
enforced and generation stops if any point exceeds it.

The inputs are rounded through float32 once (in ``cases_oracle``) and stored as
float64 copies, so every code sees the same numbers despite tmmax building its
``nk``/wavelengths in float32.

The generator refuses to write v1 when any protected path
(``tests/oracle/``, ``tests/reference/generate.py``,
``tests/reference/cases_oracle.py``) has uncommitted tracked changes, and
records ``dirty`` from those same paths.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from reference.cases_oracle import CASES_BY_ID, NK_DIR, ORACLE_CASES, db_range, description


def export_nk(case, *, mode="x64"):
    """Return the case ``nk`` as ``(n_media, n_wl)`` complex128.

    Real materials come from ``tmmax.data.create_data`` +
    ``jax.vmap(create_nk_list, (None, None, 0))`` (complex64) and are upcast
    exactly to complex128; constant-index cases use
    ``reference.synthetic.constant_table``. The float32 rounding is kept so
    every code sees identical numbers.
    """
    import jax
    import jax.numpy as jnp

    from reference import synthetic
    from reference.registry import case_data
    from tmmax.data import create_nk_list

    if mode == "f32":
        wavelengths = jnp.asarray(case.wavelengths_m, dtype=jnp.float32)
    else:
        wavelengths = jnp.asarray(case.wavelengths_m)
    if case.stack.constants is not None:
        materials = dict(case.stack.constants)
        data, names = synthetic.constant_table(materials)
        distribution = synthetic.distribution(names, list(case.stack.names))
    else:
        data, distribution = case_data(case)
    if mode == "f32":
        data = data.astype(jnp.float32)
    stacked = jax.vmap(create_nk_list, (None, None, 0))(distribution, data, wavelengths)
    return np.asarray(stacked, dtype=np.complex128).T


_ID_LAYER = re.compile(r"_n(\d+)_")


def _assert_wavelengths_in_range(case):
    if case.stack.constants is not None:
        return
    for name in sorted(set(case.stack.names)):
        low, high = db_range(name)
        for wavelength in case.wavelengths_m:
            wl_um = wavelength * 1e6
            assert low <= wl_um <= high, f"{case.id}: {wl_um:g} um is outside {name} table [{low:g}, {high:g}] um"


def _assert_id_count(case):
    match = _ID_LAYER.search(case.id)
    if match:
        assert int(match.group(1)) == case.n_layers, f"{case.id}: id says {match.group(1)} layers, case has {case.n_layers}"


def _assert_id_polarization(case):
    if case.id.endswith("_s"):
        expected = "s"
    elif case.id.endswith("_p"):
        expected = "p"
    else:
        return
    assert expected == case.polarization, f"{case.id}: id suffix says {expected}, case polarization is {case.polarization}"


RTOL = 1e-12
ATOL = 1e-30
HIGH_CONDITION_RTOL = 1e-9
TMM_T_ABS = 1e-14
CLAMP_IM_PHASE = 35.0
DPS = 50

_IMPORT_CACHE = {}


def _import(name):
    if name not in _IMPORT_CACHE:
        import importlib

        _IMPORT_CACHE[name] = importlib.import_module(name)
    return _IMPORT_CACHE[name]


def _agree(actual, expected, *, rtol=RTOL, atol=ATOL):
    """Reference comparison: relative above ``atol``, absolute below."""
    actual = float(actual)
    expected = float(expected)
    if not (np.isfinite(actual) and np.isfinite(expected)):
        return False
    scale = abs(expected)
    if scale > atol:
        return abs(actual - expected) <= rtol * scale
    return abs(actual - expected) <= atol


def layer_phase_imag_max(nk_point, d, wl, theta):
    """Maximum single-pass ``Im(phi)`` over the finite layers, from the inputs."""
    nk_point = np.asarray(nk_point, dtype=np.complex128)
    eps = nk_point**2
    xi = nk_point[0] * np.sin(theta)
    q = np.sqrt(eps - xi * xi)
    q = np.where(q.imag < 0.0, -q, q)
    phase = (2.0 * np.pi * np.asarray(d) / wl) * q[1:-1]
    return float(np.max(phase.imag)) if phase.size else 0.0


def is_analytic_zero_T(nk_point, theta):
    """True where a lossless exit has no propagating transmitted wave (T = 0)."""
    n0 = complex(nk_point[0])
    n_exit = complex(nk_point[-1])
    if n0.imag != 0.0 or n_exit.imag != 0.0:
        return False
    xi = n0.real * np.sin(theta)
    return (xi * xi) > (n_exit.real**2 + n_exit.imag**2)


def _d_list(case):
    return [np.inf, *np.asarray(case.stack.thickness_m, dtype=float), np.inf]


def _coherency(case):
    flags = case.stack.incoherent
    if flags is None or not any(flags):
        return None
    return ["i"] + ["i" if flag else "c" for flag in flags] + ["i"]


def tmm_rt(case, nk):
    """Byrnes ``tmm`` R, T over the grid (float64)."""
    tmm = _import("tmm")
    R = np.full((len(case.angles_rad), len(case.wavelengths_m)), np.nan)
    T = np.full_like(R, np.nan)
    d_list = _d_list(case)
    coherency = _coherency(case)
    for j, wl in enumerate(case.wavelengths_m):
        n_list = [complex(x) for x in nk[:, j]]
        for i, theta in enumerate(case.angles_rad):
            if coherency is None:
                out = tmm.coh_tmm(case.polarization, n_list, d_list, theta, wl)
            else:
                out = tmm.inc_tmm(case.polarization, n_list, d_list, coherency, theta, wl)
            R[i, j] = out["R"]
            T[i, j] = out["T"]
    return R, T


def pymoosh_rt(case, nk):
    """PyMoosh ``coefficient_S`` R, T; ``None`` for incoherent cases.

    Only numeric permittivities (``eps = n^2``) are passed; no material name or
    database lookup is ever used. Lengths in nm, angle in radians, polarization
    ``0`` = TE (s), ``1`` = TM (p).
    """
    if _coherency(case) is not None:
        return None
    Structure = _import("PyMoosh.classes").Structure
    coefficient_S = _import("PyMoosh.core").coefficient_S
    R = np.full((len(case.angles_rad), len(case.wavelengths_m)), np.nan)
    T = np.full_like(R, np.nan)
    thick_nm = [0.0, *[float(x) * 1e9 for x in case.stack.thickness_m], 0.0]
    pol_code = 0 if case.polarization == "s" else 1
    for j, wl in enumerate(case.wavelengths_m):
        eps = [complex(x) ** 2 for x in nk[:, j]]
        struct = Structure(eps, list(range(len(eps))), thick_nm, verbose=False, si_units=True)
        for i, theta in enumerate(case.angles_rad):
            _, _, R[i, j], T[i, j] = coefficient_S(struct, wl * 1e9, theta, pol_code)
    return R, T


def oracle_rt(case, nk):
    from oracle.smatrix_np import rt_oracle

    incoherent = case.stack.incoherent
    if incoherent is not None and not any(incoherent):
        incoherent = None
    return rt_oracle(
        nk,
        np.asarray(case.stack.thickness_m, dtype=float),
        np.asarray(case.wavelengths_m, dtype=float),
        np.asarray(case.angles_rad, dtype=float),
        case.polarization,
        None if incoherent is None else np.asarray(incoherent, dtype=bool),
    )


def _judges(case):
    if _coherency(case) is not None:
        return ["tmm.inc_tmm", "oracle", "mpmath (clamped points)"]
    return ["tmm.coh_tmm", "PyMoosh.coefficient_S", "oracle", "mpmath (clamped points)"]


def mpmath_rt(nk_point, d, wl, theta, pol):
    """50-digit independent recursion (guide section 3); never calls the oracle.

    Written directly from ``q = sqrt(eps - xi^2)`` (physical branch), the
    Fresnel interface coefficients and the substrate-to-top Airy recursion.
    """
    mp = _import("mpmath")
    old_dps = mp.mp.dps
    mp.mp.dps = DPS
    try:
        nkv = [mp.mpc(complex(x)) for x in np.asarray(nk_point)]
        dv = [mp.mpf(float(x)) for x in np.asarray(d)]
        wlm = mp.mpf(float(wl))
        thm = mp.mpf(float(theta))
        eps = [x * x for x in nkv]
        xi = nkv[0] * mp.sin(thm)
        q = []
        for e in eps:
            value = mp.sqrt(e - xi * xi)
            if mp.im(value) < 0:
                value = -value
            q.append(value)

        def _fresnel(j):
            ni, nf = nkv[j], nkv[j + 1]
            qi, qf = q[j], q[j + 1]
            ci, cf = qi / ni, qf / nf
            if pol == "s":
                den = qi + qf
                return (qi - qf) / den, 2 * qi / den
            den = nf * ci + ni * cf
            return (nf * ci - ni * cf) / den, 2 * qi / den

        r = []
        t = []
        for j in range(len(dv) + 1):
            a, b = _fresnel(j)
            r.append(a)
            t.append(b)
        r_tot, t_tot = r[-1], t[-1]
        for j in range(len(dv) - 1, -1, -1):
            phase = q[j + 1] * 2 * mp.pi * dv[j] / wlm
            e = mp.exp(1j * phase)
            e2 = e * e
            den = 1 + r[j] * r_tot * e2
            r_tot = (r[j] + r_tot * e2) / den
            t_tot = t[j] * t_tot * e / den
        ni, nf = nkv[0], nkv[-1]
        qi, qf = q[0], q[-1]
        ci, cf = qi / ni, qf / nf
        if pol == "s":
            ratio = mp.re(nf * cf) / mp.re(ni * ci)
        else:
            ratio = mp.re(nf * mp.conj(cf)) / mp.re(ni * mp.conj(ci))
        R = mp.re(r_tot * mp.conj(r_tot))
        T = mp.re(t_tot * mp.conj(t_tot) * ratio)
        return float(R), float(T)
    finally:
        mp.mp.dps = old_dps


def mpmath_easy_check():
    """The mpmath recursion must match tmm to 1e-12 on two easy non-clamped points."""
    tmm = _import("tmm")
    checks = [
        ("oracle_angle_s", 0, 0),
        ("oracle_ge_s", 1, 1),
    ]
    record = {}
    for case_id, i, j in checks:
        case = CASES_BY_ID[case_id]
        nk = export_nk(case)
        nk_point = np.asarray(nk[:, j], dtype=np.complex128)
        wl = case.wavelengths_m[j]
        theta = case.angles_rad[i]
        R_mp, T_mp = mpmath_rt(nk_point, case.stack.thickness_m, wl, theta, case.polarization)
        out = tmm.coh_tmm(
            case.polarization,
            [complex(x) for x in nk_point],
            _d_list(case),
            theta,
            wl,
        )
        if not _agree(out["R"], R_mp) or not _agree(out["T"], T_mp):
            raise SystemExit(f"mpmath vs tmm failed on {case_id}[{i},{j}]: {R_mp!r},{T_mp!r} vs {out['R']!r},{out['T']!r}")
        record[case_id] = {
            "point": [i, j],
            "R_diff": abs(R_mp - out["R"]),
            "T_diff": abs(T_mp - out["T"]),
        }
    return record


def _all_agree(orR, orT, tmmR, tmmT, pymR, pymT):
    """True when every applicable float64 judge matches the oracle at 1e-12."""
    if not (_agree(orR, tmmR) and _agree(orT, tmmT)):
        return False
    if pymR is not None:
        if not (_agree(orR, pymR) and _agree(orT, pymT)):
            return False
        if not (_agree(tmmR, pymR) and _agree(tmmT, pymT)):
            return False
    return True


HARD_CASE_IDS = (
    "oracle_ge50_s",
    "oracle_ge50_p",
    "oracle_ge50_ir_s",
    "oracle_ge50_ir_p",
    "oracle_ftir_5p0_s",
    "oracle_ftir_5p0_p",
    "oracle_qw_n1000_s",
    "oracle_qw_n1000_p",
)


def mpmath_hard_cases():
    """Full mpmath R/T for the hard cases (Ge 50 um, FTIR 5 um, 1000-layer mirror)."""
    out = {}
    for case_id in HARD_CASE_IDS:
        case = CASES_BY_ID[case_id]
        nk = export_nk(case)
        n_ang = len(case.angles_rad)
        n_wl = len(case.wavelengths_m)
        R_mp = np.full((n_ang, n_wl), np.nan)
        T_mp = np.full_like(R_mp, np.nan)
        for j, wl in enumerate(case.wavelengths_m):
            nk_point = np.asarray(nk[:, j], dtype=np.complex128)
            for i, theta in enumerate(case.angles_rad):
                R_mp[i, j], T_mp[i, j] = mpmath_rt(nk_point, case.stack.thickness_m, wl, theta, case.polarization)
        R_or, T_or = oracle_rt(case, nk)
        out[case_id] = {
            "R": R_mp,
            "T": T_mp,
            "R_diff": float(np.max(np.abs(R_mp - R_or))),
            "T_diff": float(np.max(np.abs(T_mp - T_or))),
        }
    return out


def _rel(actual, expected):
    """Relative difference (absolute when the reference is at or below ATOL)."""
    actual = float(actual)
    expected = float(expected)
    if abs(expected) > ATOL:
        return abs(actual - expected) / abs(expected)
    return abs(actual - expected)


def _excluded_entry(i, j, R_or, T_or, R_tmm, T_tmm, R_pym, T_pym):
    return {
        "point": [i, j],
        "R_oracle": float(R_or[i, j]),
        "T_oracle": float(T_or[i, j]),
        "R_tmm": float(R_tmm[i, j]),
        "T_tmm": float(T_tmm[i, j]),
        "R_pym": None if R_pym is None else float(R_pym[i, j]),
        "T_pym": None if T_pym is None else float(T_pym[i, j]),
    }


def build_case(case, *, use_mpmath=False):
    """Run every judge for one case and return arrays plus per-point metadata.

    Point classes:
    - ``analytic``: lossless exit, ``xi^2 > Re(eps_exit)`` -> frozen ``T = 0``,
      ``R`` from tmm (tmm's ``T`` checked only to ``1e-14`` absolute).
    - ``clamped``: some layer has ``Im(phi) > 35`` -> tmm is not a T judge;
      frozen from mpmath.
    - ``high_condition``: the float64 judges cannot reach 1e-12 (near grazing,
      89.9 deg) but all agree with mpmath to 1e-9; frozen from mpmath.
    - ``normal`` / ``incoherent``: tmm (and PyMoosh for coherent) agree with
      the oracle at 1e-12 -> frozen from tmm.
    - ``excluded``: the float64 judges disagree above 1e-12 and mpmath is not
      within 1e-9; the point is left out of ``refs_v1``.
    """
    nk = export_nk(case)
    n_ang = len(case.angles_rad)
    n_wl = len(case.wavelengths_m)
    R_or, T_or = oracle_rt(case, nk)
    R_tmm, T_tmm = tmm_rt(case, nk)
    incoherent = _coherency(case) is not None
    R_pym, T_pym = (None, None) if incoherent else pymoosh_rt(case, nk)

    R = np.full((n_ang, n_wl), np.nan)
    T = np.full((n_ang, n_wl), np.nan)
    tags = {}
    clamped = []
    analytic = []
    high = []
    excluded = []
    high_rel = {"tmm": 0.0, "pym": 0.0, "oracle": 0.0}
    diffs = {
        "tmm": {"R": 0.0, "T": 0.0},
        "pym": {"R": 0.0, "T": 0.0},
        "mp": {"R": 0.0, "T": 0.0},
    }
    problems = []

    for j, wl in enumerate(case.wavelengths_m):
        nk_point = np.asarray(nk[:, j], dtype=np.complex128)
        for i, theta in enumerate(case.angles_rad):
            key = f"{i}_{j}"
            is_clamped = layer_phase_imag_max(nk_point, case.stack.thickness_m, wl, theta) > CLAMP_IM_PHASE
            if is_clamped:
                tags[key] = "clamped"
                clamped.append([i, j])
                if not use_mpmath:
                    continue
                R_mp, T_mp = mpmath_rt(nk_point, case.stack.thickness_m, wl, theta, case.polarization)
                R[i, j], T[i, j] = R_mp, T_mp
                diffs["mp"]["R"] = max(diffs["mp"]["R"], abs(R_mp - R_or[i, j]))
                diffs["mp"]["T"] = max(diffs["mp"]["T"], abs(T_mp - T_or[i, j]))
                if not _agree(R_or[i, j], R_mp):
                    problems.append(f"{key}: clamped R oracle {R_or[i, j]!r} vs mpmath {R_mp!r}")
                if not _agree(T_or[i, j], T_mp):
                    problems.append(f"{key}: clamped T oracle {T_or[i, j]!r} vs mpmath {T_mp!r}")
                continue
            if is_analytic_zero_T(nk_point, theta):
                tags[key] = "analytic"
                analytic.append([i, j])
                R[i, j] = R_tmm[i, j]
                T[i, j] = 0.0
                if not _agree(R_or[i, j], R_tmm[i, j]):
                    problems.append(f"{key}: analytic R oracle {R_or[i, j]!r} vs tmm {R_tmm[i, j]!r}")
                if abs(T_tmm[i, j]) > TMM_T_ABS:
                    problems.append(f"{key}: analytic tmm T {T_tmm[i, j]:.3e} > {TMM_T_ABS:.0e}")
                continue

            pymR = None if R_pym is None else R_pym[i, j]
            pymT = None if T_pym is None else T_pym[i, j]

            if incoherent:
                # mpmath has no incoherent solver; trust the tmm/oracle pair.
                if not _all_agree(R_or[i, j], T_or[i, j], R_tmm[i, j], T_tmm[i, j], pymR, pymT):
                    tags[key] = "excluded"
                    excluded.append(_excluded_entry(i, j, R_or, T_or, R_tmm, T_tmm, R_pym, T_pym))
                    continue
                tags[key] = "incoherent"
                R[i, j], T[i, j] = R_tmm[i, j], T_tmm[i, j]
                diffs["tmm"]["R"] = max(diffs["tmm"]["R"], abs(R_tmm[i, j] - R_or[i, j]))
                diffs["tmm"]["T"] = max(diffs["tmm"]["T"], abs(T_tmm[i, j] - T_or[i, j]))
                continue

            if not use_mpmath:
                # Classification pass: accept mutual tmm/PyMoosh/oracle 1e-12.
                if not _all_agree(R_or[i, j], T_or[i, j], R_tmm[i, j], T_tmm[i, j], pymR, pymT):
                    tags[key] = "excluded"
                    excluded.append(_excluded_entry(i, j, R_or, T_or, R_tmm, T_tmm, R_pym, T_pym))
                    continue
                tags[key] = "normal"
                R[i, j], T[i, j] = R_tmm[i, j], T_tmm[i, j]
                continue

            R_mp, T_mp = mpmath_rt(nk_point, case.stack.thickness_m, wl, theta, case.polarization)
            rel_tmm = max(_rel(R_tmm[i, j], R_mp), _rel(T_tmm[i, j], T_mp))
            rel_or = max(_rel(R_or[i, j], R_mp), _rel(T_or[i, j], T_mp))
            rel_pym = 0.0
            if pymR is not None:
                rel_pym = max(_rel(pymR, R_mp), _rel(pymT, T_mp))
            worst = max(rel_tmm, rel_or, rel_pym)
            if worst > HIGH_CONDITION_RTOL:
                problems.append(
                    f"{key}: high-condition rel diff {worst:.3e} > {HIGH_CONDITION_RTOL:.0e} "
                    f"(tmm {rel_tmm:.3e}, pym {rel_pym:.3e}, oracle {rel_or:.3e})"
                )
                tags[key] = "excluded"
                excluded.append(_excluded_entry(i, j, R_or, T_or, R_tmm, T_tmm, R_pym, T_pym))
                continue
            if worst > RTOL:
                tags[key] = "high_condition"
                high.append([i, j])
                R[i, j], T[i, j] = R_mp, T_mp
                high_rel["tmm"] = max(high_rel["tmm"], rel_tmm)
                high_rel["pym"] = max(high_rel["pym"], rel_pym)
                high_rel["oracle"] = max(high_rel["oracle"], rel_or)
                diffs["mp"]["R"] = max(diffs["mp"]["R"], abs(R_mp - R_or[i, j]))
                diffs["mp"]["T"] = max(diffs["mp"]["T"], abs(T_mp - T_or[i, j]))
                continue

            if not _all_agree(R_or[i, j], T_or[i, j], R_tmm[i, j], T_tmm[i, j], pymR, pymT):
                tags[key] = "excluded"
                excluded.append(_excluded_entry(i, j, R_or, T_or, R_tmm, T_tmm, R_pym, T_pym))
                continue
            tags[key] = "normal"
            R[i, j], T[i, j] = R_tmm[i, j], T_tmm[i, j]
            diffs["tmm"]["R"] = max(diffs["tmm"]["R"], abs(R_tmm[i, j] - R_or[i, j]))
            diffs["tmm"]["T"] = max(diffs["tmm"]["T"], abs(T_tmm[i, j] - T_or[i, j]))
            if R_pym is not None:
                diffs["pym"]["R"] = max(diffs["pym"]["R"], abs(R_pym[i, j] - R_tmm[i, j]))
                diffs["pym"]["T"] = max(diffs["pym"]["T"], abs(T_pym[i, j] - T_tmm[i, j]))

    meta = {
        "tags": tags,
        "clamped": clamped,
        "analytic": analytic,
        "high_condition": high,
        "excluded": excluded,
        "high_condition_max_rel": high_rel,
        "diffs": diffs,
        "judges": _judges(case),
    }
    return {"case": case, "nk": nk, "R": R, "T": T, "meta": meta, "problems": problems}


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


_PROTECTED_PATHS = (
    "tests/oracle",
    "tests/reference/generate.py",
    "tests/reference/cases_oracle.py",
)


def _protected_dirty():
    """True when a protected path has uncommitted tracked changes."""
    out = _git("status", "--porcelain", "--untracked-files=no", "--", *_PROTECTED_PATHS)
    return bool(out.strip())


def _guard_committed():
    """Refuse to write v1 if the oracle or the generator cases are uncommitted."""
    if _protected_dirty():
        out = _git("status", "--porcelain", "--", *_PROTECTED_PATHS)
        raise SystemExit(f"refuse to write refs_v1: commit the protected paths first. Uncommitted:\n{out}")


def _source_hashes(cases):
    names = set()
    for case in cases:
        if case.stack.constants is None:
            names.update(case.stack.names)
    return {name: _sha256_file(NK_DIR / f"{name}.npy") for name in sorted(names)}


def _description(case):
    return description(case.id)


def _frozen_source(meta):
    if meta["clamped"] or meta["high_condition"]:
        return "tmm (normal/analytic R), mpmath (clamped/high-condition)"
    return "tmm (normal), analytic T=0"


def write_refs(results, easy, hard):
    import datetime as _dt
    import json
    import os

    from tmmax import nk_data_dir  # noqa: F401  (ensures the package resolves)

    _guard_committed()
    dirty = _protected_dirty()
    arrays = {}
    cases_json = {}
    for result in results:
        case = result["case"]
        meta = result["meta"]
        arrays[f"{case.id}/nk"] = np.asarray(result["nk"], dtype=np.complex128)
        arrays[f"{case.id}/d"] = np.asarray(case.stack.thickness_m, dtype=np.float64)
        arrays[f"{case.id}/R"] = np.asarray(result["R"], dtype=np.float64)
        arrays[f"{case.id}/T"] = np.asarray(result["T"], dtype=np.float64)
        if case.id in hard:
            arrays[f"{case.id}/R_mp"] = np.asarray(hard[case.id]["R"], dtype=np.float64)
            arrays[f"{case.id}/T_mp"] = np.asarray(hard[case.id]["T"], dtype=np.float64)
        nk_f32 = export_nk(case, mode="f32")
        nk_diff = float(np.max(np.abs(nk_f32 - result["nk"]))) if result["nk"].size else 0.0
        pym = meta["diffs"]["pym"]
        cases_json[case.id] = {
            "case_id": case.id,
            "description": _description(case),
            "polarization": case.polarization,
            "n_layers": case.n_layers,
            "kind": case.kind,
            "bug": case.bug,
            "judges": meta["judges"],
            "frozen_source": _frozen_source(meta),
            "thickness_m": [float(x) for x in case.stack.thickness_m],
            "incoherent": (None if case.stack.incoherent is None else [bool(x) for x in case.stack.incoherent]),
            "wavelengths_m": [float(x) for x in case.wavelengths_m],
            "angles_rad": [float(x) for x in case.angles_rad],
            "nk_mode": "x64",
            "nk_f32_max_abs_diff_from_x64": nk_diff,
            "tmm_max_abs_diff_oracle": meta["diffs"]["tmm"],
            "pymoosh_max_abs_diff_tmm": (None if meta["diffs"]["pym"] is None else meta["diffs"]["pym"]),
            "mpmath_used": bool(meta["clamped"] or meta["high_condition"] or case.id in hard),
            "clamped_points": meta["clamped"],
            "analytic_zero_T_points": meta["analytic"],
            "high_condition_points": meta["high_condition"],
            "high_condition_max_rel": meta["high_condition_max_rel"],
            "excluded_points": meta["excluded"],
            "point_tags": meta["tags"],
        }

    npz_path = Path(__file__).resolve().parent / "refs_v1.npz"
    np.savez_compressed(npz_path, **arrays)
    size = os.path.getsize(npz_path)
    if size >= 3_000_000:
        raise SystemExit(f"refs_v1.npz is {size} bytes, over the 3 MB limit")
    npz_sha = _sha256_file(npz_path)

    provenance = {
        "schema_version": 1,
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": _git("rev-parse", "HEAD"),
        "dirty": dirty,
        "generator": "tests/reference/generate.py",
        "nk_mode": "x64",
        "tmmax_baseline": "dc4b904",
        "versions": _versions(),
        "tolerance": {
            "rtol": RTOL,
            "atol": ATOL,
            "tmm_T_abs_at_analytic_zero": TMM_T_ABS,
            "clamp_im_phase": CLAMP_IM_PHASE,
            "mpmath_dps": DPS,
        },
        "mpmath_easy_check": easy,
        "source_hashes": _source_hashes([r["case"] for r in results]),
        "npz_sha256": npz_sha,
        "npz_size_bytes": size,
        "npz_limit_bytes": 3_000_000,
        "cases": cases_json,
    }
    json_path = Path(__file__).resolve().parent / "refs_v1.json"
    json_path.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    _write_readme(provenance)
    print(f"wrote {npz_path.name} ({size} bytes, sha256 {npz_sha[:12]}...)")
    print(f"wrote {json_path.name} and README.md")


def _versions():
    import platform
    from importlib.metadata import version

    def _v(name):
        try:
            return version(name)
        except Exception:
            return None

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tmm": _v("tmm"),
        "PyMoosh": _v("PyMoosh"),
        "mpmath": _v("mpmath"),
        "jax": _v("jax"),
        "jaxlib": _v("jaxlib"),
    }


def _write_readme(provenance):
    text = f"""# tests/reference — float64 oracle reference data (TEST-05)

`refs_v1.npz` and `refs_v1.json` hold frozen reflection/transmission values from
independent codes for the TEST-05 case set. The float64 NumPy oracle in
`tests/oracle/` is tested against them; `tmmax` float32/x64 and the new core are
judged against the same arrays.

## Provenance

- generated: {provenance["created"]}
- git HEAD: `{provenance["git_head"]}` (dirty tracked files: {provenance["dirty"]})
- nk mode: {provenance["nk_mode"]} (JAX_ENABLE_X64=1; database float64 -> complex128)
- tmmax baseline the cases were designed against: `{provenance["tmmax_baseline"]}`
- versions: {provenance["versions"]}
- tolerances: {provenance["tolerance"]}

Frozen R/T come only from independent judges (Byrnes `tmm` 0.2.0, PyMoosh 4.0.1,
mpmath at {DPS} digits), never from the oracle. Each point carries one class:

- `normal` / `incoherent`: tmm (and PyMoosh for coherent stacks) agree with the
  oracle to 1e-12 relative (1e-30 absolute); frozen from tmm.
- `analytic`: lossless total-internal-reflection points, frozen `T = 0`; R from
  tmm (tmm's `T` there is only a floor and is not used).
- `clamped`: a layer has `Im(phi) > 35`, so tmm clamps the phase; frozen from
  mpmath at {DPS} digits.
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
"""
    (Path(__file__).resolve().parent / "README.md").write_text(text, encoding="utf-8")


def main():
    print(f"{len(ORACLE_CASES)} oracle cases")
    for name in ("Air", "Ge", "ITO", "TiO2", "SiO2", "Y2O3"):
        low, high = db_range(name)
        print(f"  {name}: {low:g} .. {high:g} um")
    import jax

    assert jax.config.jax_enable_x64, "run the generator with JAX_ENABLE_X64=1 (must-do A)"
    easy = mpmath_easy_check()
    print("mpmath vs tmm (easy points):", easy)
    hard = mpmath_hard_cases()
    for case_id, info in hard.items():
        print(f"  mpmath {case_id}: max|dR|={info['R_diff']:.3e} max|dT|={info['T_diff']:.3e}")
    failures = []
    total_excluded = 0
    total_clamped = 0
    results = []
    for case in ORACLE_CASES:
        _assert_id_count(case)
        _assert_id_polarization(case)
        _assert_wavelengths_in_range(case)
        result = build_case(case, use_mpmath=True)
        results.append(result)
        nk = result["nk"]
        assert nk.shape == (case.n_layers + 2, len(case.wavelengths_m))
        assert nk.dtype == np.complex128
        meta = result["meta"]
        total_excluded += len(meta["excluded"])
        total_clamped += len(meta["clamped"])
        if meta["excluded"]:
            print(f"  {case.id}: {len(meta['excluded'])} excluded point(s)")
        if result["problems"]:
            failures.extend(f"{case.id}: {p}" for p in result["problems"])
    if failures:
        raise SystemExit("gate failed:\n" + "\n".join(failures[:40]))
    print(f"judge gate: tmm and PyMoosh agree with the oracle on every accepted point ({total_excluded} excluded, {total_clamped} clamped)")
    write_refs(results, easy, hard)


if __name__ == "__main__":
    main()
