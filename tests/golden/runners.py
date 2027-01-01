"""Runners that turn a :class:`tests.golden.cases.Case` into NumPy outputs.

``run_case`` is pure with respect to the filesystem: it reads material data and
returns a flat ``dict[str, np.ndarray]``. The Byrnes reference is computed only
by the recorder (``tools/regen_golden.py``) through ``byrnes_reference``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from golden.cases import Case


def _pol_array(polarization):
    if polarization == "s":
        return jnp.array([False], dtype=bool)
    if polarization == "p":
        return jnp.array([True], dtype=bool)
    raise ValueError(f"unknown polarization {polarization!r}")


def _stack_data(material_list):
    from tmmax.data import create_data, material_distribution_to_set

    material_set, distribution = material_distribution_to_set(material_list)
    data = create_data(material_set)
    return material_set, distribution, data


def _stack_nk_angles(material_list, wavelength, angle, polarization):
    from tmmax.angle import compute_layer_angles
    from tmmax.data import create_nk_list

    material_set, distribution, data = _stack_data(material_list)
    nk = create_nk_list(distribution, data, wavelength)
    pol = _pol_array(polarization)
    angles = compute_layer_angles(angle, nk, pol)
    return material_set, distribution, data, nk, angles, pol


def _tmm(params):
    from tmmax.tmm import tmm

    coherency = params.get("coherency")
    coherency = None if coherency is None else jnp.asarray(coherency)
    R, T = tmm(
        material_list=params["material_list"],
        thickness_list=jnp.asarray(params["thickness"]),
        wavelength_arr=jnp.asarray(params["wavelengths"]),
        angle_of_incidences=jnp.asarray(params["angles"]),
        coherency_list=coherency,
        polarization=params["polarization"],
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _tmm_coh(params):
    from tmmax.tmm import tmm_coh

    R, T = tmm_coh(
        material_list=params["material_list"],
        thickness_list=jnp.asarray(params["thickness"]),
        wavelength_arr=jnp.asarray(params["wavelengths"]),
        angle_of_incidences=jnp.asarray(params["angles"]),
        polarization=params["polarization"],
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _vectorized_coh(params):
    from tmmax.tmm import vectorized_coh_tmm

    _, distribution, data = _stack_data(params["material_list"])
    polarization = params["polarization"]
    if polarization == "scalar_s":
        pol = jnp.array(False)
    else:
        pol = _pol_array(polarization)
    R, T = vectorized_coh_tmm(
        data,
        distribution,
        jnp.asarray(params["thickness"]),
        jnp.asarray(params["wavelengths"]),
        jnp.asarray(params["angles"]),
        pol,
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _vectorized_incoh(params):
    from tmmax.tmm import find_coh_and_incoh_indices, vectorized_incoh_tmm

    _, distribution, data = _stack_data(params["material_list"])
    coherency = jnp.asarray(params["coherency"])
    groups_f, incoh_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))
    R, T = vectorized_incoh_tmm(
        data,
        distribution,
        jnp.asarray(params["thickness"]),
        groups_f,
        incoh_f,
        index_f,
        groups_b,
        index_b,
        jnp.asarray(params["wavelengths"]),
        jnp.asarray(params["angles"]),
        _pol_array(params["polarization"]),
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _single_coh(params):
    from tmmax.tmm import tmm_coh_single_wl_angle_point

    _, distribution, data, _, _, pol = _stack_nk_angles(
        params["material_list"],
        params["wavelength"],
        params["angle"],
        params["polarization"],
    )
    R, T = tmm_coh_single_wl_angle_point(
        data,
        distribution,
        jnp.asarray(params["thickness"]),
        jnp.asarray(params["wavelength"]),
        jnp.asarray(params["angle"]),
        pol,
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _single_coh_jit(params):
    from tmmax.tmm import tmm_coh_single_wl_angle_point_jit

    _, distribution, data, _, _, pol = _stack_nk_angles(
        params["material_list"],
        params["wavelength"],
        params["angle"],
        params["polarization"],
    )
    R, T = tmm_coh_single_wl_angle_point_jit(
        data,
        distribution,
        jnp.asarray(params["thickness"]),
        jnp.asarray(params["wavelength"]),
        jnp.asarray(params["angle"]),
        pol,
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _single_incoh(params):
    from tmmax.tmm import find_coh_and_incoh_indices, tmm_incoh_single_wl_angle_point

    _, distribution, data, _, _, pol = _stack_nk_angles(
        params["material_list"],
        params["wavelength"],
        params["angle"],
        params["polarization"],
    )
    coherency = jnp.asarray(params["coherency"])
    groups_f, incoh_f, index_f = find_coh_and_incoh_indices(coherency)
    groups_b, _, index_b = find_coh_and_incoh_indices(jnp.flip(coherency))
    R, T = tmm_incoh_single_wl_angle_point(
        data,
        distribution,
        jnp.asarray(params["thickness"]),
        groups_f,
        incoh_f,
        index_f,
        groups_b,
        index_b,
        jnp.asarray(params["wavelength"]),
        jnp.asarray(params["angle"]),
        pol,
    )
    return {"R": np.asarray(R), "T": np.asarray(T)}


def _find_coh(params):
    from tmmax.tmm import find_coh_and_incoh_indices

    groups, incoh, index = find_coh_and_incoh_indices(jnp.asarray(params["coherency"]))
    return {
        "coherent_groups": np.asarray(groups),
        "incoherent_indices": np.asarray(incoh),
        "coherency_indices": np.asarray(index),
    }


def _layer_angles(params):
    _, _, _, _, angles, _ = _stack_nk_angles(
        params["material_list"],
        params["wavelength"],
        params["angle"],
        params["polarization"],
    )
    return {"angles": np.asarray(angles)}


def _fresnel_s(params):
    from tmmax.fresnel import fresnel_s

    return {
        "rt": np.asarray(
            fresnel_s(
                jnp.asarray(params["n1"]),
                jnp.asarray(params["n2"]),
                jnp.asarray(params["theta1"]),
                jnp.asarray(params["theta2"]),
            )
        )
    }


def _fresnel_p(params):
    from tmmax.fresnel import fresnel_p

    return {
        "rt": np.asarray(
            fresnel_p(
                jnp.asarray(params["n1"]),
                jnp.asarray(params["n2"]),
                jnp.asarray(params["theta1"]),
                jnp.asarray(params["theta2"]),
            )
        )
    }


def _compute_kz(params):
    from tmmax.wavevector import compute_kz

    _, _, _, nk, angles, _ = _stack_nk_angles(
        params["material_list"],
        params["wavelength"],
        params["angle"],
        params["polarization"],
    )
    return {"kz": np.asarray(compute_kz(nk, angles, jnp.asarray(params["wavelength"])))}


def _inc_layer_pass(params):
    from tmmax.wavevector import compute_inc_layer_pass

    phases = np.asarray(params["phases_real"]) + 1j * np.asarray(params["phases_imag"])
    result = compute_inc_layer_pass(jnp.asarray(params["indices"]), jnp.asarray(phases))
    return {"layer_passes": np.asarray(result)}


def _compute_rt(params):
    from tmmax.reflect_transmit import compute_rt

    _, _, _, nk, angles, pol = _stack_nk_angles(
        params["material_list"],
        params["wavelength"],
        params["angle"],
        params["polarization"],
    )
    return {"rt": np.asarray(compute_rt(nk, angles, pol))}


def _coh_matmul(params):
    from tmmax.cascaded_matmul import coh_cascaded_matrix_multiplication

    phases = np.asarray(params["phases_real"]) + 1j * np.asarray(params["phases_imag"])
    rts = np.stack([np.asarray(params["r_real"]), np.asarray(params["t_real"])], axis=1)
    matrix = coh_cascaded_matrix_multiplication(jnp.asarray(phases), jnp.asarray(rts))
    return {"matrix": np.asarray(matrix)}


def _incoh_matmul(params):
    from tmmax.cascaded_matmul import incoh_cascaded_matrix_multiplication

    forward = np.stack([np.asarray(params["forward_r"]), np.asarray(params["forward_t"])], axis=1)
    backward = np.stack([np.asarray(params["backward_r"]), np.asarray(params["backward_t"])], axis=1)
    matrix = incoh_cascaded_matrix_multiplication(
        jnp.asarray(forward),
        jnp.asarray(backward),
        jnp.asarray(params["layer_passes"]),
    )
    return {"matrix": np.asarray(matrix)}


def _create_data(params):
    from tmmax.data import create_data

    return {"data": np.asarray(create_data(list(params["materials"])))}


def _create_data_subsets(params):
    from tmmax.data import create_data

    return {label: np.asarray(create_data(list(names))) for label, names in params["subsets"].items()}


def _create_nk_list(params):
    from tmmax.data import create_data, create_nk_list

    data = create_data(list(params["materials"]))
    nk = create_nk_list(
        jnp.asarray(params["distribution"]),
        data,
        jnp.asarray(params["wavelength"]),
    )
    return {"nk": np.asarray(nk)}


def _material_distribution_to_set(params):
    from tmmax.data import material_distribution_to_set

    material_set, distribution = material_distribution_to_set(params["material_list"])
    canonical = {name: index for index, name in enumerate(sorted(set(material_set)))}
    names = np.array(sorted(canonical))
    mapping = np.array([canonical[name] for name in names], dtype=np.int64)
    remapped = np.array(
        [canonical[material_set[int(index)]] for index in np.asarray(distribution)],
        dtype=np.asarray(distribution).dtype,
    )
    return {"names": names, "mapping": mapping, "distribution": remapped}


def _common_wavelength_band(params):
    from tmmax.data import common_wavelength_band

    low, high = common_wavelength_band(list(params["materials"]))
    return {"band": np.array([low, high])}


def _chromatic_dispersion(params):
    from tmmax.data import calculate_chromatic_dispersion

    return {"dispersion": np.asarray(calculate_chromatic_dispersion(params["material"]))}


def _max_absorption(params):
    from tmmax.data import get_max_absorption_wavelength

    return {"wavelength": np.asarray(get_max_absorption_wavelength(params["material"]))}


def _gen_random(params):
    from jax import random

    from tmmax.analysis import generate_random_deviated_thicknesses

    samples = generate_random_deviated_thicknesses(
        random.PRNGKey(0),
        jnp.asarray(params["thicknesses"]),
        jnp.asarray(params["deviations"]),
        params["n"],
    )
    return {"samples": np.asarray(samples)}


def _thickness_sensitivity(params):
    from tmmax.analysis import thickness_sensitivity

    coherency = params.get("coherency")
    coherency = None if coherency is None else jnp.asarray(coherency)
    R_dev, T_dev = thickness_sensitivity(
        material_list=params["material_list"],
        thickness_list=jnp.asarray(params["thickness"]),
        thickness_deviation_list=jnp.asarray(params["deviations"]),
        wavelength_arr=jnp.asarray(params["wavelengths"]),
        angle_of_incidences=jnp.asarray(params["angles"]),
        coherency_list=coherency,
        polarization=params["polarization"],
        sensitivity_analysis_sample_num=params["n"],
        seed=params["seed"],
    )
    return {"R_deviation": np.asarray(R_dev), "T_deviation": np.asarray(T_dev)}


def _thickness_sensitivity_pinned(params):
    """``thickness_sensitivity`` with pinned thickness samples (no PRNG draw).

    The sampler is replaced inside ``tmmax.analysis`` because
    ``thickness_sensitivity`` looks the name up in its own module. The case is
    therefore deterministic and independent of the JAX PRNG flags, and the
    runner works on the baseline sources exactly as on the current ones.
    """
    import tmmax.analysis as analysis

    samples = jnp.asarray(params["samples"])
    coherency = params.get("coherency")
    coherency = None if coherency is None else jnp.asarray(coherency)
    original = analysis.generate_random_deviated_thicknesses
    analysis.generate_random_deviated_thicknesses = lambda **kwargs: samples
    try:
        R_dev, T_dev = analysis.thickness_sensitivity(
            material_list=params["material_list"],
            thickness_list=jnp.asarray(params["thickness"]),
            thickness_deviation_list=jnp.asarray(params["deviations"]),
            wavelength_arr=jnp.asarray(params["wavelengths"]),
            angle_of_incidences=jnp.asarray(params["angles"]),
            coherency_list=coherency,
            polarization=params["polarization"],
            sensitivity_analysis_sample_num=params["n"],
            seed=params["seed"],
        )
    finally:
        analysis.generate_random_deviated_thicknesses = original
    return {"R_deviation": np.asarray(R_dev), "T_deviation": np.asarray(T_dev)}


def _materials(params):
    from tmmax.tmm import tmm

    thickness = jnp.asarray([params["thickness"]])
    angles = jnp.asarray(params["angles"])
    R_rows = []
    T_rows = []
    from tmmax.data import create_data

    for name in params["materials"]:
        wavelength_axis = np.asarray(create_data([name]))[0, 0, :]
        grid = jnp.asarray(np.linspace(np.min(wavelength_axis), np.max(wavelength_axis), 3))
        R, T = tmm(
            material_list=["Air", name, "Air"],
            thickness_list=thickness,
            wavelength_arr=grid,
            angle_of_incidences=angles,
            polarization=params["polarization"],
        )
        R_rows.append(np.asarray(R))
        T_rows.append(np.asarray(T))
    return {"R": np.stack(R_rows), "T": np.stack(T_rows)}


RUNNERS = {
    "tmm": _tmm,
    "tmm_coh": _tmm_coh,
    "vectorized_coh": _vectorized_coh,
    "vectorized_incoh": _vectorized_incoh,
    "single_coh": _single_coh,
    "single_coh_jit": _single_coh_jit,
    "single_incoh": _single_incoh,
    "find_coh": _find_coh,
    "layer_angles": _layer_angles,
    "fresnel_s": _fresnel_s,
    "fresnel_p": _fresnel_p,
    "compute_kz": _compute_kz,
    "inc_layer_pass": _inc_layer_pass,
    "compute_rt": _compute_rt,
    "coh_matmul": _coh_matmul,
    "incoh_matmul": _incoh_matmul,
    "create_data": _create_data,
    "create_data_subsets": _create_data_subsets,
    "create_nk_list": _create_nk_list,
    "material_distribution_to_set": _material_distribution_to_set,
    "common_wavelength_band": _common_wavelength_band,
    "chromatic_dispersion": _chromatic_dispersion,
    "max_absorption": _max_absorption,
    "gen_random": _gen_random,
    "thickness_sensitivity": _thickness_sensitivity,
    "thickness_sensitivity_pinned": _thickness_sensitivity_pinned,
    "materials": _materials,
}


def run_case(case: Case) -> dict:
    """Run one case and return its flat dictionary of NumPy arrays."""
    return RUNNERS[case.runner](case.params)


def _byrnes_polarization(params):
    polarization = params["polarization"]
    return "s" if polarization == "scalar_s" else polarization


def byrnes_reference(case: Case) -> dict:
    """Independent float64 reference for a ``known_bug`` case, via Byrnes tmm."""
    import tmm as byrnes

    from tmmax.data import create_data, create_nk_list, material_distribution_to_set

    params = case.params
    material_list = params["material_list"]
    thickness = [float(value) for value in np.asarray(params["thickness"])]
    if "wavelengths" in params:
        wavelengths = [float(value) for value in np.asarray(params["wavelengths"])]
    else:
        wavelengths = [float(params["wavelength"])]
    if "angles" in params:
        angles = [float(value) for value in np.asarray(params["angles"])]
    else:
        angles = [float(params["angle"])]
    coherency = params.get("coherency")
    polarization = _byrnes_polarization(params)

    R = np.zeros((len(angles), len(wavelengths)), dtype=np.float64)
    T = np.zeros((len(angles), len(wavelengths)), dtype=np.float64)
    for column, wavelength in enumerate(wavelengths):
        material_set, distribution = material_distribution_to_set(material_list)
        data = create_data(material_set)
        nk = create_nk_list(distribution, data, wavelength)
        n_list = [complex(value) for value in np.asarray(nk)]
        d_list = [np.inf] + thickness + [np.inf]
        for row, angle in enumerate(angles):
            # Byrnes needs n0*sin(th0) real; for a dissipative incidence medium use a
            # complex th0 that keeps the in-plane wavevector real (his docs).
            n0 = n_list[0]
            th0 = np.arcsin(np.real(n0) * np.sin(angle) / n0)
            if coherency is None:
                result = byrnes.coh_tmm(polarization, n_list, d_list, th0, wavelength)
            else:
                interior = ["i" if int(value) == 1 else "c" for value in coherency]
                c_list = ["i"] + interior + ["i"]
                result = byrnes.inc_tmm(polarization, n_list, d_list, c_list, th0, wavelength)
            R[row, column] = result["R"]
            T[row, column] = result["T"]
    if case.runner == "single_incoh":
        return {"ref_R": R[0, 0], "ref_T": T[0, 0]}
    return {"ref_R": R, "ref_T": T}
