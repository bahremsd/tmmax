"""FIX-04: overflow, before-value, master-bit-identity and clamp tests.

Expected R/T values come from the frozen Byrnes ``tmm`` 0.2.0 float64 files in
``tests/reference/data/overflow_*.npz`` (see ``tools/make_reference_overflow.py``).
The master before-values and the deterministic sweep come from the same
generator run inside a master worktree.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import x64_enabled

from reference.overflow_cases import BEFORE_IDS, CASES

tmm = pytest.importorskip("tmm")

DATA_DIR = Path(__file__).resolve().parent / "data"


def _mode() -> str:
    return "x64" if x64_enabled() else "f32"


def _load(case_id: str) -> dict:
    with np.load(DATA_DIR / f"{case_id}.npz", allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _pol(case):
    return jnp.array([case.polarization == "p"], dtype=bool)


def _case_nk(case):
    from tmmax.data import create_data, create_nk_list, material_distribution_to_set

    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    rows = [np.asarray(create_nk_list(distribution, data, jnp.asarray(wavelength))) for wavelength in case.wavelengths_m]
    return np.stack(rows).astype(np.complex128)


def _assert_same_nk(case, stored_nk):
    live = _case_nk(case)
    assert live.shape == stored_nk.shape, f"{case.id}: nk shape changed"
    if x64_enabled():
        bound = 1e-15
    else:
        bound = np.finfo(np.float32).eps * np.maximum(1.0, np.abs(stored_nk))
    if not np.allclose(live, stored_nk, rtol=0.0, atol=bound):
        worst = float(np.max(np.abs(live - stored_nk)))
        raise AssertionError(f"{case.id}: live nk differs from the stored nk ({worst:.3e})")


def _run_public(case):
    from tmmax.tmm import tmm as tmmax_tmm

    R, T = tmmax_tmm(
        list(case.names),
        jnp.asarray(case.thickness_m),
        jnp.asarray(case.wavelengths_m),
        jnp.asarray(case.angles_rad),
        coherency_list=None,
        polarization=case.polarization,
    )
    return np.asarray(R), np.asarray(T)


def _assert_finite(R, T):
    assert np.all(np.isfinite(R)), f"R is not finite: {R!r}"
    assert np.all(np.isfinite(T)), f"T is not finite: {T!r}"
    assert np.all(T >= 0.0), f"T is negative: {T!r}"


def _assert_against_byrnes(R, T, stored):
    _assert_finite(R, T)
    np.testing.assert_allclose(R, stored["R"], rtol=0.0, atol=1e-6)
    bound = np.maximum(1e-6 * stored["T"], 1e-30)
    assert np.all(np.abs(T - stored["T"]) <= bound), (
        f"T differs from Byrnes by more than max(1e-6*T, 1e-30): |dT| max = {np.max(np.abs(T - stored['T'])):.3e}"
    )


_COHERENT_IDS = (
    "overflow_ge50_s",
    "overflow_ge50_p",
    "overflow_qw200",
    "overflow_qw500",
    "overflow_evanescent",
    "overflow_midabs_ge",
)


@pytest.mark.parametrize("case_id", _COHERENT_IDS)
def test_overflow_matches_byrnes(case_id):
    case = CASES[case_id]
    stored = _load(case_id)
    _assert_same_nk(case, stored["nk"])
    R, T = _run_public(case)
    _assert_against_byrnes(R, T, stored)


def test_jit_twin_ge50_matches_byrnes():
    """The jit twin (its own clamp site) is finite and matches Byrnes for Ge 50 um."""
    from tmmax.data import create_data, material_distribution_to_set
    from tmmax.tmm import tmm_coh_single_wl_angle_point_jit

    case = CASES["overflow_ge50_s"]
    stored = _load(case.id)
    _assert_same_nk(case, stored["nk"])
    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    R, T = tmm_coh_single_wl_angle_point_jit(
        data,
        distribution,
        jnp.asarray(case.thickness_m),
        jnp.asarray(case.wavelengths_m[0]),
        jnp.asarray(case.angles_rad[0]),
        _pol(case),
    )
    _assert_against_byrnes(np.asarray(R), np.asarray(T), stored)


def test_evanescent_really_exceeds_88():
    """The chosen case must exercise |Im delta| > 88 on the live data."""
    from tmmax.angle import compute_layer_angles
    from tmmax.data import create_data, create_nk_list, material_distribution_to_set
    from tmmax.wavevector import compute_kz

    case = CASES["overflow_evanescent"]
    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    nk = create_nk_list(distribution, data, jnp.asarray(case.wavelengths_m[0]))
    angles = compute_layer_angles(jnp.asarray(case.angles_rad[0]), nk, _pol(case))
    kz = compute_kz(nk, angles, jnp.asarray(case.wavelengths_m[0]))
    phases = jnp.multiply(kz.at[1:-1].get(), jnp.asarray(case.thickness_m))
    assert float(np.max(np.abs(np.imag(np.asarray(phases))))) > 88.0


@pytest.mark.parametrize("case_id", BEFORE_IDS)
def test_midabs_keeps_finite_old_output(case_id):
    """35 < |Im delta| < 88: the new result stays within 1e-6 of master and Byrnes."""
    case = CASES[case_id]
    stored = _load(case_id)
    before = _load(f"{case_id}_before_{_mode()}")
    R, T = _run_public(case)
    _assert_against_byrnes(R, T, stored)
    _assert_finite(np.asarray(before["R"]), np.asarray(before["T"]))
    np.testing.assert_allclose(R, before["R"], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(T, before["T"], rtol=0.0, atol=1e-6)


def test_incoherent_group_with_thick_absorber():
    """The coherent group inside the incoherent path has |Im delta| > 88 (Byrnes inc_tmm).

    The group bounds and the phase slice are derived exactly as the incoherent
    kernel derives them (``find_coh_and_incoh_indices`` -> negative coherency
    index -> ``coherent_layer_indices[coherency_index - 1]`` -> the
    ``start_index:last_index - 1`` slice).
    """
    from tmmax.angle import compute_layer_angles
    from tmmax.data import create_data, create_nk_list, material_distribution_to_set
    from tmmax.reflect_transmit import compute_coh_r_t_magnitudes_incoh_film, compute_rt
    from tmmax.tmm import find_coh_and_incoh_indices, vectorized_incoh_tmm
    from tmmax.wavevector import compute_kz

    case = CASES["overflow_incoh_ge"]
    stored = _load(case.id)
    _assert_same_nk(case, stored["nk"])

    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    angle = jnp.asarray(case.angles_rad[0])
    nk = create_nk_list(distribution, data, wavelength)
    angles = compute_layer_angles(angle, nk, _pol(case))
    kz = compute_kz(nk, angles, wavelength)
    phases = jnp.multiply(kz.at[1:-1].get(), jnp.asarray(case.thickness_m))
    rt = jnp.squeeze(compute_rt(nk, angles, _pol(case)))

    coherency = jnp.asarray([1 if flag else 0 for flag in case.incoherent])
    groups_f, incoh_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))

    groups = np.asarray(groups_f)
    coherent_entries = [int(value) for value in np.asarray(index_f) if int(value) < 0]
    assert len(coherent_entries) == 1, f"expected one coherent group, got {coherent_entries}"
    coherency_index = abs(coherent_entries[0])
    start_index = int(groups[coherency_index - 1, 0]) - 1
    last_index = int(groups[coherency_index - 1, 1]) + 1
    group_phases = np.asarray(phases[start_index : last_index - 1])
    assert group_phases.size > 0, "the coherent-group phase slice is empty"
    group_max = float(np.max(np.abs(np.imag(group_phases))))
    assert group_max > 88.0, f"the kernel's phase slice is not opaque enough: {group_max}"

    group_R, group_T = compute_coh_r_t_magnitudes_incoh_film(coherency_index, groups_f, rt, phases, nk, angles, _pol(case))
    _assert_finite(np.asarray(group_R), np.asarray(group_T))

    R, T = vectorized_incoh_tmm(
        data,
        distribution,
        jnp.asarray(case.thickness_m),
        groups_f,
        incoh_f,
        index_f,
        groups_b,
        index_b,
        jnp.asarray(case.wavelengths_m),
        jnp.asarray(case.angles_rad),
        _pol(case),
    )
    _assert_against_byrnes(np.asarray(R), np.asarray(T), stored)


# ---------------------------------------------------------------------------
# Master bit-identity: deterministic sweep recorded from the master worktree
# ---------------------------------------------------------------------------


def _sweep():
    return _load(f"fix04_sweep_before_{_mode()}")


def test_sweep_master_bits():
    """Every finite master sweep stack keeps r, t and the public matrix bits."""
    from tmmax.angle import compute_layer_angles
    from tmmax.cascaded_matmul import coh_cascaded_matrix_multiplication
    from tmmax.data import create_nk_list
    from tmmax.reflect_transmit import compute_rt
    from tmmax.tmm import tmm_coh_single_wl_angle_point
    from tmmax.wavevector import compute_kz

    sweep = _sweep()
    data = jnp.asarray(sweep["data"])
    wavelength = jnp.asarray(float(sweep["wavelength"]))
    angle = jnp.asarray(float(sweep["angle"]))
    pol = jnp.array([False], dtype=bool)
    equal = 0
    fired = 0
    for i, depth in enumerate(np.asarray(sweep["n_layers"])):
        depth = int(depth)
        distribution = jnp.asarray(sweep["distribution"][i, : depth + 2], dtype=jnp.int32)
        thickness = jnp.asarray(sweep["thickness"][i, :depth])
        nk = create_nk_list(distribution, data, wavelength)
        angles = compute_layer_angles(angle, nk, pol)
        kz = compute_kz(nk, angles, wavelength)
        phases = jnp.multiply(kz.at[1:-1].get(), thickness)
        rt = jnp.squeeze(compute_rt(nk, angles, pol))
        rt_rows = rt.at[1:, :].get()

        public = np.asarray(coh_cascaded_matrix_multiplication(phases=phases, rts=rt_rows))
        R, T = tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, angle, pol)
        R = np.asarray(R)
        T = np.asarray(T)
        assert np.all(np.isfinite(public)) and np.all(np.isfinite(R)) and np.all(np.isfinite(T))
        assert np.array_equal(public, sweep["matrix"][i]), f"matrix changed at stack {i}"
        assert np.float64(R) == np.float64(sweep["R"][i]), f"R changed at stack {i}"
        assert np.float64(T) == np.float64(sweep["T"][i]), f"T changed at stack {i}"
        equal += 1
        fired += int(bool(sweep["fired"][i]))
    assert equal == len(np.asarray(sweep["n_layers"]))
    assert fired > 0, "the sweep must include stacks where the rescale fires"


# ---------------------------------------------------------------------------
# Clamp and normaliser bit identity (property tests)
# ---------------------------------------------------------------------------


def _bits(x) -> bytes:
    return np.asarray(x).tobytes()


def test_clamp_opacity_bit_identity_at_limit():
    from tmmax.wavevector import _clamp_opacity

    delta = jnp.asarray(
        [1.2 - 34.999999j, -3.0 + 0.0j, 0.5 + 34.5j, -2.0 - 35.0j],
        dtype=jnp.complex64,
    )
    out = _clamp_opacity(delta)
    assert _bits(out) == _bits(delta)
    clipped = _clamp_opacity(jnp.asarray([1.0 + 60.0j, 2.0 - 60.0j], dtype=jnp.complex64))
    np.testing.assert_allclose(np.imag(np.asarray(clipped)), [35.0, -35.0], rtol=0.0)
    np.testing.assert_allclose(np.real(np.asarray(clipped)), [1.0, 2.0], rtol=0.0)


def test_pow2_normalise_is_bit_identity_below_K():
    from tmmax.cascaded_matmul import _pow2_normalise

    X = jnp.asarray([[1.5 + 2.5j, -3.0 + 0.25j], [0.5 - 1.0j, 2.0 + 0.0j]], dtype=jnp.complex64)
    out, e = _pow2_normalise(X, jnp.zeros((), dtype=jnp.int32))
    assert _bits(out) == _bits(X)
    assert int(e) == 0


def test_scaled_cascade_bit_identity_small_stack():
    """Below every threshold, the scaled scan reproduces the master ops bit for bit."""
    from tmmax.cascaded_matmul import _coh_cascaded_scaled, _rescale_complex

    phases = jnp.asarray([0.1, 0.5, 0.9], dtype=jnp.complex64)
    rts = jnp.asarray([[0.1, 0.9], [-0.2, 0.8], [0.3, 0.7]], dtype=jnp.complex64)
    stack = jnp.concat([jnp.expand_dims(phases, 1), rts], axis=1)

    carry = jnp.eye(2, dtype=stack.dtype)
    for row in stack:
        u = jnp.exp(jnp.multiply(jnp.array([-1j], dtype=stack.dtype), row.at[0].get()))
        v = jnp.exp(jnp.multiply(jnp.array([1j], dtype=stack.dtype), row.at[0].get()))
        m01 = jnp.multiply(row.at[1].get(), u)
        m10 = jnp.multiply(row.at[1].get(), v)
        step = jnp.squeeze(
            jnp.multiply(
                jnp.true_divide(1, row.at[2].get()),
                jnp.array([[u, m01], [m10, v]]),
            )
        )
        carry = jnp.dot(carry, step)

    matrix, exponent = _coh_cascaded_scaled(phases=phases, rts=rts)
    assert int(exponent) == 0
    assert _bits(_rescale_complex(matrix, exponent)) == _bits(carry)


def test_clamp_opacity_property():
    hypothesis = pytest.importorskip("hypothesis")
    given = hypothesis.given
    strategies = hypothesis.strategies

    from tmmax.wavevector import _clamp_opacity

    @given(
        strategies.floats(-5.0, 5.0, width=32, allow_nan=False, allow_infinity=False),
        strategies.floats(-100.0, 100.0, width=32, allow_nan=False, allow_infinity=False),
    )
    def check(real, imag):
        value = jnp.asarray(complex(real, imag), dtype=jnp.complex64)
        imag32 = float(np.float32(imag))
        out = _clamp_opacity(value)
        if abs(imag32) <= 35.0:
            assert _bits(out) == _bits(value)
        else:
            clipped = float(np.float32(np.clip(imag32, -35.0, 35.0)))
            assert float(np.imag(np.asarray(out))) == clipped
            assert abs(float(np.imag(np.asarray(out)))) <= 35.0

    check()


# ---------------------------------------------------------------------------
# Gradients (guide section 8 / TEST-07 style)
# ---------------------------------------------------------------------------


def _grad_thickness(case):
    from tmmax.data import create_data, material_distribution_to_set
    from tmmax.tmm import tmm_coh_single_wl_angle_point

    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    wavelength = jnp.asarray(case.wavelengths_m[0])
    angle = jnp.asarray(case.angles_rad[0])
    pol = _pol(case)
    thickness = jnp.asarray(case.thickness_m)

    def reflectance(thickness):
        R, _ = tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, angle, pol)
        return jnp.squeeze(R)

    def transmittance(thickness):
        _, T = tmm_coh_single_wl_angle_point(data, distribution, thickness, wavelength, angle, pol)
        return jnp.squeeze(T)

    return reflectance, transmittance, thickness


def test_grad_finite_for_clamped_ge():
    """Ge 50 um is clamped; gradients are finite and stay at the roundoff floor.

    The clamp freezes ``Im delta`` only, so the real phase still moves. The
    physical sensitivity is ~exp(-70), but the forward divide by an ``exp(35)``
    carrier leaves absolute roundoff ~``eps * k0 * n`` in ``dR/dd``. The bound
    below is that floor (100 eps k0 n), far below any non-clamped sensitivity.
    """
    from tmmax.angle import compute_layer_angles
    from tmmax.data import create_data, create_nk_list, material_distribution_to_set
    from tmmax.wavevector import compute_kz

    case = CASES["overflow_ge50_s"]
    reflectance, transmittance, thickness = _grad_thickness(case)
    dR = np.asarray(jax.grad(reflectance)(thickness))
    dT = np.asarray(jax.grad(transmittance)(thickness))
    assert np.all(np.isfinite(dR))
    assert np.all(np.isfinite(dT))

    material_set, distribution = material_distribution_to_set(list(case.names))
    data = create_data(material_set)
    nk = create_nk_list(distribution, data, jnp.asarray(case.wavelengths_m[0]))
    angles = compute_layer_angles(jnp.asarray(case.angles_rad[0]), nk, _pol(case))
    kz = compute_kz(nk, angles, jnp.asarray(case.wavelengths_m[0]))
    scale = float(np.max(np.abs(np.asarray(kz))))
    eps = float(np.finfo(np.asarray(dR).dtype).eps)
    bound = 100.0 * eps * scale
    assert float(np.max(np.abs(dR))) <= bound, (float(np.max(np.abs(dR))), bound)
    assert float(np.max(np.abs(dT))) <= bound, (float(np.max(np.abs(dT))), bound)


def test_grad_matches_finite_difference_thin_ge():
    """A varying absorbing layer: jax.grad within the D1 gradient tier of FD."""
    case = CASES["overflow_ge50_s"]._replace(thickness_m=(100e-9,))
    reflectance, transmittance, thickness = _grad_thickness(case)
    dR = np.asarray(jax.grad(reflectance)(thickness))
    dT = np.asarray(jax.grad(transmittance)(thickness))
    step = 1e-9 if not x64_enabled() else 1e-12
    fdR = np.asarray((reflectance(thickness + step) - reflectance(thickness - step)) / (2 * step))
    fdT = np.asarray((transmittance(thickness + step) - transmittance(thickness - step)) / (2 * step))
    tol = 1e-6 if x64_enabled() else 1e-3
    np.testing.assert_allclose(dR, fdR, rtol=tol, atol=tol * np.max(np.abs(fdR)))
    np.testing.assert_allclose(dT, fdT, rtol=tol, atol=tol * np.max(np.abs(fdT)))


@pytest.mark.skipif(not x64_enabled(), reason="the deep-stack rescale fires only under x64")
def test_grad_matches_finite_difference_where_rescale_fires():
    """x64 central difference for an inner layer of a deep absorbing stack.

    A passive lossless deep mirror has R = 1, so dR/dd sits at the roundoff
    floor; this stack absorbs, so R is mid-range and the value varies while the
    coherent carry still grows past 2**K and the rescale fires.
    """
    from tests.reference.synthetic import constant_table
    from tests.reference.synthetic import distribution as make_dist
    from tmmax.angle import compute_layer_angles
    from tmmax.cascaded_matmul import coh_matmul
    from tmmax.data import create_nk_list
    from tmmax.reflect_transmit import compute_rt
    from tmmax.tmm import tmm_coh_single_wl_angle_point
    from tmmax.wavevector import compute_kz

    materials = {"air": 1.0 + 0j, "A": 3.0 + 0j, "B": 1.5 + 0.5j}
    depth = 600
    labels = ["air"] + ["A" if index % 2 == 0 else "B" for index in range(depth)] + ["air"]
    rng = np.random.default_rng(1)
    thickness = tuple(float(rng.uniform(20e-9, 200e-9)) for _ in range(depth))
    data, names = constant_table(materials)
    dist = make_dist(names, labels)
    wavelength = jnp.asarray(550e-9)
    angle = jnp.asarray(0.0)
    pol = jnp.array([False])
    thick = jnp.asarray(thickness)

    nk = create_nk_list(dist, data, wavelength)
    angles = compute_layer_angles(angle, nk, pol)
    kz = compute_kz(nk, angles, wavelength)
    phases = jnp.multiply(kz.at[1:-1].get(), thick)
    rt = jnp.squeeze(compute_rt(nk, angles, pol))
    stack = jnp.concat([jnp.expand_dims(phases, 1), rt.at[1:, :].get()], axis=1)
    K = int(jnp.finfo(jnp.real(stack).dtype).maxexp // 4)

    def step(carry, row):
        result, _ = coh_matmul(carry, row)
        return result, jnp.max(jnp.abs(result))

    _, per_step = jax.lax.scan(step, jnp.eye(2, dtype=stack.dtype), stack)
    assert float(jnp.max(per_step)) >= 2.0**K, "the rescale does not fire in this stack"

    def reflectance(thickness):
        R, _ = tmm_coh_single_wl_angle_point(data, dist, thickness, wavelength, angle, pol)
        return jnp.squeeze(R)

    value = float(reflectance(thick))
    assert 0.01 < value < 0.99, f"R is saturated at {value}"
    dR = np.asarray(jax.grad(reflectance)(thick))
    index = 2
    step_m = 1e-12
    bump = jnp.zeros_like(thick).at[index].set(step_m)
    fd = float((reflectance(thick + bump) - reflectance(thick - bump)) / (2 * step_m))
    assert np.all(np.isfinite(dR))
    assert abs(fd) > 1.0
    np.testing.assert_allclose(float(dR[index]), fd, rtol=1e-6, atol=1e-6 * abs(fd))
