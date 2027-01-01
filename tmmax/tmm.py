from functools import partial
from typing import List, Text, Tuple

import jax.numpy as jnp  # jax's numpy library we will use for all general mathematical operations
import numpy as np  # just for np.any in the tmm function for checking input values
from jax import (  # Importing jit for JIT compilation and vmap for efficient vectorization
    Array,  # Type definition for JAX arrays
    jit,
    lax,
    vmap,
)
from jax.core import Tracer  # Edge-only test: is a wavelength array still traced?
from jax.typing import ArrayLike  # JAX type hint for array-like objects (supports numpy, JAX arrays, etc.)

from .angle import compute_layer_angles, compute_layer_angles_static
from .cascaded_matmul import (
    _coh_cascaded_scaled,
    _incoh_cascaded_scaled,
    _rescale_complex,
    coh_cascaded_matrix_multiplication,
    compute_first_layer_matrix_coherent,
    compute_first_layer_matrix_incoherent,
    incoh_cascaded_matrix_multiplication,
)
from .data import create_data, create_nk_list, material_distribution_to_set
from .incoherent import coherency_structure
from .materials.range_check import check_range
from .reflect_transmit import (
    calculate_reflectance_from_coeff,
    calculate_transmittace_from_coeff,
    calculate_transmittace_from_coeff_static,
    compute_r_t_magnitudes_incoh,
    compute_rt,
    compute_rt_static,
)
from .wavevector import _clamp_opacity, compute_inc_layer_pass, compute_kz


def find_coh_and_incoh_indices(coherency_list: ArrayLike):
    """
    This function determines the coherent and incoherent layers in an optical multilayer thin-film stack.
    It analyzes the `coherency_list` to identify consecutive coherent layers and incoherent layers,
    returning structured information about these layers for further processing in optical simulations.

    Arguments:
        coherency_list (ArrayLike): An array of integers (dtype=int32) representing the coherency states of the layers.
                                    The array has N elements for a multilayer stack with N layers, where:
                                    - 0 indicates a coherent layer.
                                    - 1 indicates an incoherent layer.

    Returns:
        1. coherent_groups (Array): A 2D array where each row specifies the start and end indices of consecutive coherent layers.
        2. incoherent_indices (Array): A 1D array containing indices of incoherent layers.
        3. coherency_indices (Array): A 1D array containing all coherent groups and incoherent layers, where:
            - Positive indices correspond to incoherent layers.
            - Negative indices correspond to coherent stacks, and their (absolute values - 1) indicate the index of the stack in coherent_groups.

    Example:
        Input: coherency_list = [0, 0, 0, 1, 0, 0, 1] for the multilayer thin film  [ Air | TiO2, SiO2, TiO2, Al2O3, SiO2, TiO2, SiO2 | Air ]
        Output:
            coherent_groups = [[1, 3], [5, 6]]
            incoherent_indices = [0, 4, 7, 8]
            coherency_indices = [0, -1, 4, -2, 7, 8]
    """

    # The plan is static data, so it is built in plain Python instead of about forty small JAX programs (INC-01).
    plan = coherency_structure(np.asarray(coherency_list) == 1)
    dtype = jnp.asarray(0).dtype
    return (
        jnp.asarray(np.array(plan.groups_fwd, dtype=int).reshape(-1, 2), dtype=dtype),
        jnp.asarray(plan.incoh_idx_fwd, dtype=dtype),
        jnp.asarray(plan.order_fwd, dtype=dtype),
    )


def tmm_coh_single_wl_angle_point(
    data: ArrayLike,
    material_distribution: ArrayLike,
    thickness_list: ArrayLike,
    wavelength: ArrayLike,
    angle_of_incidence: ArrayLike,
    polarization: ArrayLike,
) -> Array:
    """
    This function implements the JIT-ed version of Transfer Matrix Method (TMM) to
    compute the reflectance (R) and transmittance (T) of a coherent multilayer thin-film
    structure for a given wavelength, angle of incidence, and polarization.

    Arguments:
    ----------
    data: ArrayLike
        A 2D array where each row corresponds to the refractive index (n) and extinction
        coefficient (k) data of a specific material. The first axis length is the number of
        materials, and the second axis is the length of the nk vs wavelength data for each
        material.

    material_distribution: ArrayLike
        An array of integers specifying the material index for each layer in the multilayer
        structure, including the incoming and outgoing medium. Its length is N + 2, where
        N is the number of thin-film layers.

    thickness_list: ArrayLike
        A 1D array of floats representing the physical thickness of each thin-film layer.
        Its length is N, corresponding to the N layers in the multilayer structure.

    wavelength: ArrayLike
        The wavelength of the light wave (in the same units as the nk data). This is used
        to calculate the optical properties for the specific wavelength.

    angle_of_incidence: ArrayLike
        The angle (in radians) of the incoming light with respect to the normal of the
        multilayer thin-film surface.

    polarization: ArrayLike
        Specifies the polarization state of the light wave. If `False`, the light is
        s-polarized (E field is perpendicular to the plane of incidence), and if `True`,
        it is p-polarized (E field is parallel to the plane of incidence).

    Returns:
    --------
    Tuple of two scalars:
        R: Reflectance (a value between 0 and 1, representing the ratio of reflected power
           to incident power).
        T: Transmittance (a value between 0 and 1, representing the ratio of transmitted
           power to incident power).
    """

    # Create a list of refractive indices and extinction coefficients for each layer
    # at the given wavelength using the provided material distribution.
    nk_list = create_nk_list(material_distribution, data, wavelength)

    lossless_inc = jnp.imag(nk_list.at[0].get()) == 0
    lossless_exit = jnp.imag(nk_list.at[-1].get()) == 0
    tir = lossless_inc & lossless_exit & (jnp.real(jnp.multiply(nk_list.at[0].get(), jnp.sin(angle_of_incidence))) > jnp.real(nk_list.at[-1].get()))
    grazing = lossless_inc & (jnp.cos(angle_of_incidence) <= 0)

    # Compute the angles of light propagation within each layer based on Snell's Law
    # and the input angle of incidence.
    layer_angles = compute_layer_angles(angle_of_incidence, nk_list, polarization)

    # Compute the z-component of the wavevector (kz) in each layer, which is wavelength-dependent.
    kz = compute_kz(nk_list, layer_angles, wavelength)

    # Compute the phase change in each layer due to the thickness of the layer.
    # Excludes the incoming and outgoing media (index 0 and -1).
    layer_phases = jnp.multiply(kz.at[1:-1].get(), thickness_list)
    layer_phases = _clamp_opacity(layer_phases)

    # Calculate reflection and transmission coefficients at each layer interface.
    # Excludes the incoming and outgoing media.
    rt = jnp.squeeze(compute_rt(nk_list=nk_list, angles=layer_angles, polarization=polarization))

    # Multiply transfer matrices for all internal layers to compute the combined matrix.
    # This represents the cumulative effect of reflections and transmissions.
    tr_matrix, coherent_exponent = _coh_cascaded_scaled(phases=layer_phases, rts=rt.at[1:, :].get())

    # Incorporate the reflection and transmission coefficients of the incoming medium
    # into the total transfer matrix.
    tr_matrix = jnp.multiply(jnp.true_divide(1, rt.at[0, 1].get()), jnp.dot(jnp.array([[1, rt.at[0, 0].get()], [rt.at[0, 0].get(), 1]]), tr_matrix))

    # Extract the complex reflectance coefficient (r) from the total transfer matrix.
    r = jnp.true_divide(tr_matrix.at[1, 0].get(), tr_matrix.at[0, 0].get())

    # Extract the complex transmittance coefficient (t): undo the exact power-of-two carry.
    t = _rescale_complex(jnp.true_divide(1, tr_matrix.at[0, 0].get()), -coherent_exponent)

    # Compute the reflectance (R) from the reflectance coefficient.
    R = calculate_reflectance_from_coeff(r)

    # Compute the transmittance (T) from the transmittance coefficient, accounting for
    # impedance matching and angle-dependent factors in the incoming and outgoing media.
    # Set T = 0 exactly for lossless TIR and at grazing incidence (double where keeps grad finite)
    safe_angle = jnp.where(grazing, jnp.zeros_like(angle_of_incidence), angle_of_incidence)
    T = calculate_transmittace_from_coeff(
        t, nk_list.at[0].get(), safe_angle, nk_list.at[-1].get(), layer_angles.at[-1].get(), polarization
    )  # calculate T
    T = jnp.where(tir | grazing, jnp.zeros_like(T), T)

    # Return the computed reflectance and transmittance values as the output.
    return R, T


def _coh_point(
    data: ArrayLike, material_distribution: ArrayLike, thickness_list: ArrayLike, wavelength: ArrayLike, angle_of_incidence: ArrayLike, pol: str
):
    """Coherent per-point kernel for one statically chosen polarization.

    The arithmetic is the body of ``tmm_coh_single_wl_angle_point`` copied
    unchanged; only the three ``jnp.select`` dispatch calls become the static
    helpers. ``pol`` is a Python string, so only that polarization is evaluated.
    """
    # Create a list of refractive indices and extinction coefficients for each layer
    # at the given wavelength using the provided material distribution.
    nk_list = create_nk_list(material_distribution, data, wavelength)

    lossless_inc = jnp.imag(nk_list.at[0].get()) == 0
    lossless_exit = jnp.imag(nk_list.at[-1].get()) == 0
    tir = lossless_inc & lossless_exit & (jnp.real(jnp.multiply(nk_list.at[0].get(), jnp.sin(angle_of_incidence))) > jnp.real(nk_list.at[-1].get()))
    grazing = lossless_inc & (jnp.cos(angle_of_incidence) <= 0)

    # Compute the angles of light propagation within each layer based on Snell's Law
    # and the input angle of incidence.
    layer_angles = compute_layer_angles_static(angle_of_incidence, nk_list, pol)

    # Compute the z-component of the wavevector (kz) in each layer, which is wavelength-dependent.
    kz = compute_kz(nk_list, layer_angles, wavelength)

    # Compute the phase change in each layer due to the thickness of the layer.
    # Excludes the incoming and outgoing media (index 0 and -1).
    layer_phases = jnp.multiply(kz.at[1:-1].get(), thickness_list)
    layer_phases = _clamp_opacity(layer_phases)

    # Calculate reflection and transmission coefficients at each layer interface.
    # Excludes the incoming and outgoing media.
    rt = jnp.squeeze(compute_rt_static(nk_list=nk_list, angles=layer_angles, pol=pol))

    # Multiply transfer matrices for all internal layers to compute the combined matrix.
    # This represents the cumulative effect of reflections and transmissions.
    tr_matrix, coherent_exponent = _coh_cascaded_scaled(phases=layer_phases, rts=rt.at[1:, :].get())

    # Incorporate the reflection and transmission coefficients of the incoming medium
    # into the total transfer matrix.
    tr_matrix = jnp.multiply(jnp.true_divide(1, rt.at[0, 1].get()), jnp.dot(jnp.array([[1, rt.at[0, 0].get()], [rt.at[0, 0].get(), 1]]), tr_matrix))

    # Extract the complex reflectance coefficient (r) from the total transfer matrix.
    r = jnp.true_divide(tr_matrix.at[1, 0].get(), tr_matrix.at[0, 0].get())

    # Extract the complex transmittance coefficient (t): undo the exact power-of-two carry.
    t = _rescale_complex(jnp.true_divide(1, tr_matrix.at[0, 0].get()), -coherent_exponent)

    # Compute the reflectance (R) from the reflectance coefficient.
    R = calculate_reflectance_from_coeff(r)

    # Compute the transmittance (T) from the transmittance coefficient, accounting for
    # impedance matching and angle-dependent factors in the incoming and outgoing media.
    # Set T = 0 exactly for lossless TIR and at grazing incidence (double where keeps grad finite)
    safe_angle = jnp.where(grazing, jnp.zeros_like(angle_of_incidence), angle_of_incidence)
    T = calculate_transmittace_from_coeff_static(
        t, nk_list.at[0].get(), safe_angle, nk_list.at[-1].get(), layer_angles.at[-1].get(), pol
    )  # calculate T
    T = jnp.where(tir | grazing, jnp.zeros_like(T), T)

    # Return the computed reflectance and transmittance values as the output.
    return R, T


def tmm_incoh_single_wl_angle_point(
    data: ArrayLike,
    material_distribution: ArrayLike,
    thickness_list: ArrayLike,
    coherent_layer_indices_forward: ArrayLike,
    incoherent_layer_indices_forward: ArrayLike,
    coherency_indices_forward: ArrayLike,
    coherent_layer_indices_backward: ArrayLike,
    coherency_indices_backward: ArrayLike,
    wavelength: ArrayLike,
    angle_of_incidence: ArrayLike,
    polarization: ArrayLike,
) -> Array:
    """
    This function implements the Transfer Matrix Method (TMM) to compute the reflectance (R)
    and transmittance (T) of a incoherent multilayer thin-film structure for a given wavelength,
    angle of incidence, and polarization.

    Arguments:
    ----------
    data: ArrayLike
        A 2D array where each row corresponds to the refractive index (n) and extinction
        coefficient (k) data of a specific material. The first axis length is the number of
        materials, and the second axis is the length of the nk vs wavelength data for each
        material.

    material_distribution: ArrayLike
        An array of integers specifying the material index for each layer in the multilayer
        structure, including the incoming and outgoing medium. Its length is N + 2, where
        N is the number of thin-film layers.

    thickness_list: ArrayLike
        A 1D array of floats representing the physical thickness of each thin-film layer.
        Its length is N, corresponding to the N layers in the multilayer structure.

    coherent_layer_indices_forward: ArrayLike
        Indices of coherent layers for forward propagation.

    incoherent_layer_indices_forward: ArrayLike
        Indices of incoherent layers for forward propagation.

    coherency_indices_forward: ArrayLike
        Indices defining coherency conditions in forward direction.

    coherent_layer_indices_backward: ArrayLike
        Indices of coherent layers for backward propagation.

    coherency_indices_backward: ArrayLike
        Indices defining coherency conditions in backward direction.

    wavelength: ArrayLike
        The wavelength of the light wave (in the same units as the nk data). This is used
        to calculate the optical properties for the specific wavelength.

    angle_of_incidence: ArrayLike
        The angle (in radians) of the incoming light with respect to the normal of the
        multilayer thin-film surface.

    polarization: ArrayLike
        Specifies the polarization state of the light wave. If `False`, the light is
        s-polarized (E field is perpendicular to the plane of incidence), and if `True`,
        it is p-polarized (E field is parallel to the plane of incidence).

    Returns:
    --------
    Tuple of two scalars:
        R: Reflectance (a value between 0 and 1, representing the ratio of reflected power
           to incident power).
        T: Transmittance (a value between 0 and 1, representing the ratio of transmitted
           power to incident power).
    """

    # Create a list of refractive indices and extinction coefficients for each layer
    # at the given wavelength using the provided material distribution.
    nk_list = create_nk_list(material_distribution, data, wavelength)

    # Compute the angles of light propagation within each layer based on Snell's Law
    # and the input angle of incidence.
    layer_angles = compute_layer_angles(angle_of_incidence, nk_list, polarization)

    # Compute the z-component of the wavevector (kz) in each layer, which is wavelength-dependent.
    kz = compute_kz(nk_list, layer_angles, wavelength)

    # Compute the phase change in each layer due to the thickness of the layer.
    # Excludes the incoming and outgoing media (index 0 and -1).
    layer_phases = jnp.multiply(kz.at[1:-1].get(), thickness_list)

    # Compute reflection and transmission coefficients at each interface
    rt_forward = jnp.squeeze(compute_rt(nk_list=nk_list, angles=layer_angles, polarization=polarization))
    rt_backward = jnp.squeeze(compute_rt(nk_list=jnp.flip(nk_list), angles=jnp.flip(layer_angles), polarization=polarization))

    # Compute magnitudes of reflection and transmission coefficients for forward propagation (not good for jit! update this func asap)
    forward_magnitudes = compute_r_t_magnitudes_incoh(
        coherent_layer_indices=coherent_layer_indices_forward,
        coherency_indices=coherency_indices_forward,
        rts=rt_forward,
        layer_phases=layer_phases,
        nk_list=nk_list,
        layer_angles=layer_angles,
        polarization=polarization,
    )

    # Compute magnitudes of reflection and transmission coefficients for backward propagation (not good for jit! update this func asap)
    backward_magnitudes = compute_r_t_magnitudes_incoh(
        coherent_layer_indices=coherent_layer_indices_backward,
        coherency_indices=coherency_indices_backward,
        rts=rt_backward,
        layer_phases=jnp.flip(layer_phases),
        nk_list=jnp.flip(nk_list),
        layer_angles=jnp.flip(layer_angles),
        polarization=polarization,
    )

    # Flip backward magnitudes to align with the correct propagation direction
    backward_magnitudes = jnp.flip(backward_magnitudes, axis=0)

    # Compute incoherent layer pass contributions
    layer_passes = compute_inc_layer_pass(incoherent_layer_indices_forward.at[1:-1].get() - 1, layer_phases)

    # Compute the transfer matrix for the entire multilayer structure
    tr_matrix, incoherent_exponent = _incoh_cascaded_scaled(
        forward_magnitudes=forward_magnitudes.at[1:, :].get(), backward_magnitudes=backward_magnitudes.at[1:, :].get(), layer_passes=layer_passes
    )

    # Compute the first layer matrix for the incoming medium
    first_layer_matrix = compute_first_layer_matrix_incoherent(
        r_forward=forward_magnitudes.at[0, 0].get(),
        t_forward=forward_magnitudes.at[0, 1].get(),
        r_backward=backward_magnitudes.at[0, 0].get(),
        t_backward=backward_magnitudes.at[0, 1].get(),
    )

    # Multiply the first layer matrix with the transfer matrix
    tr_matrix = jnp.dot(first_layer_matrix, tr_matrix)

    # Compute reflectance (R) and transmittance (T) from the transfer matrix elements
    R = jnp.true_divide(tr_matrix.at[1, 0].get(), tr_matrix.at[0, 0].get())
    T = jnp.ldexp(jnp.true_divide(1, tr_matrix.at[0, 0].get()), -incoherent_exponent)

    # Same lossless-TIR / grazing rule as the coherent kernels.
    lossless_inc = jnp.imag(nk_list.at[0].get()) == 0
    lossless_exit = jnp.imag(nk_list.at[-1].get()) == 0
    tir = lossless_inc & lossless_exit & (jnp.real(jnp.multiply(nk_list.at[0].get(), jnp.sin(angle_of_incidence))) > jnp.real(nk_list.at[-1].get()))
    grazing = lossless_inc & (jnp.cos(angle_of_incidence) <= 0)
    T = jnp.where(tir | grazing, jnp.zeros_like(T), T)

    # Return computed reflectance and transmittance
    return R, T


@jit
def tmm_coh_single_wl_angle_point_jit(
    data: ArrayLike,
    material_distribution: ArrayLike,
    thickness_list: ArrayLike,
    wavelength: ArrayLike,
    angle_of_incidence: ArrayLike,
    polarization: ArrayLike,
) -> Array:
    """
    This function implements the JIT-ed version of Transfer Matrix Method (TMM) to
    compute the reflectance (R) and transmittance (T) of a coherent multilayer thin-film
    structure for a given wavelength, angle of incidence, and polarization.

    Arguments:
    ----------
    data: ArrayLike
        A 2D array where each row corresponds to the refractive index (n) and extinction
        coefficient (k) data of a specific material. The first axis length is the number of
        materials, and the second axis is the length of the nk vs wavelength data for each
        material.

    material_distribution: ArrayLike
        An array of integers specifying the material index for each layer in the multilayer
        structure, including the incoming and outgoing medium. Its length is N + 2, where
        N is the number of thin-film layers.

    thickness_list: ArrayLike
        A 1D array of floats representing the physical thickness of each thin-film layer.
        Its length is N, corresponding to the N layers in the multilayer structure.

    wavelength: ArrayLike
        The wavelength of the light wave (in the same units as the nk data). This is used
        to calculate the optical properties for the specific wavelength.

    angle_of_incidence: ArrayLike
        The angle (in radians) of the incoming light with respect to the normal of the
        multilayer thin-film surface.

    polarization: ArrayLike
        Specifies the polarization state of the light wave. If `False`, the light is
        s-polarized (E field is perpendicular to the plane of incidence), and if `True`,
        it is p-polarized (E field is parallel to the plane of incidence).

    Returns:
    --------
    Tuple of two scalars:
        R: Reflectance (a value between 0 and 1, representing the ratio of reflected power
           to incident power).
        T: Transmittance (a value between 0 and 1, representing the ratio of transmitted
           power to incident power).
    Same as `jax.jit(tmm_coh_single_wl_angle_point)`.
    """

    return tmm_coh_single_wl_angle_point(data, material_distribution, thickness_list, wavelength, angle_of_incidence, polarization)


@partial(jit, static_argnames=("pol",))
def _vectorized_coh_tmm_static(
    data: ArrayLike, material_distribution: ArrayLike, thickness_list: ArrayLike, wavelengths: ArrayLike, angle_of_incidences: ArrayLike, *, pol: str
):
    """Vectorised coherent kernel for one statically chosen polarization.

    Same vmap nesting as ``vectorized_coh_tmm``: wavelength inner, angle outer,
    so the result layout stays ``(n_angles, n_wl)``.
    """
    f = partial(_coh_point, pol=pol)
    return vmap(vmap(f, (None, None, None, 0, None)), (None, None, None, None, 0))(
        data, material_distribution, thickness_list, wavelengths, angle_of_incidences
    )


@jit
def vectorized_coh_tmm(
    data: ArrayLike, material_distribution: ArrayLike, thickness_list: ArrayLike, wavelengths: ArrayLike, angle_of_incidences: ArrayLike, polarization
) -> Array:
    """
    This function is designed to vectorize the Transfer Matrix Method (TMM) calculations
    over two axes: wavelength and angle of incidence. The function uses the `jax.vmap`
    function to vectorize the `tmm_coh_single_wl_angle_point` function, which performs TMM
    calculations for a single combination of wavelength and angle of incidence. The first
    `vmap` maps over the wavelength axis, and the second `vmap` maps over the angle of
    incidence axis. The other inputs (`data`, `material_distribution`, `thickness_list`,
    and `polarization`) remain constant during the vectorized computation.

    Arguments:
    ----------
    data: ArrayLike
        A 2D array where each row corresponds to the refractive index (n) and extinction
        coefficient (k) data of a specific material. The first axis length is the number of
        materials, and the second axis is the length of the nk vs wavelength dataset for
        each material.

    material_distribution: ArrayLike
        An array of integers specifying the material index for each layer in the multilayer
        structure, including the incoming and outgoing medium. Its length is N + 2, where
        N is the number of thin-film layers.

    thickness_list: ArrayLike
        A 1D array of floats representing the physical thickness of each thin-film layer.
        Its length is N, corresponding to the N layers in the multilayer structure.

    wavelengths: ArrayLike
        The wavelengths of the light wave (in the same units as the nk data). This is used
        to calculate the optical properties for the specific wavelength.

    angle_of_incidences: ArrayLike
        The angles (in radians) of the incoming light with respect to the normal of the
        multilayer thin-film surface.

    polarization: ArrayLike
        Specifies the polarization state of the light wave. If `False`, the light is
        s-polarized (perpendicular to the plane of incidence), and if `True`, it is
        p-polarized (parallel to the plane of incidence).

    Returns:
    --------
        Tuple[jnp.ndarray, jnp.ndarray]: A tuple containing two arrays:
            - The first array represents the reflection coefficients.
            - The second array represents the transmission coefficients.
            Both arrays have indices corresponding to angle of incidence (first index) and wavelength (second index).
    """

    # The flag is a JAX array, so it cannot be a static jit argument; squeeze the
    # leading (1,) axis so shape (1,) and shape () both work, then branch with
    # lax.cond. The flag is not batched, so this stays a real branch.
    flag = jnp.squeeze(polarization).astype(bool)
    args = (data, material_distribution, thickness_list, wavelengths, angle_of_incidences)
    return lax.cond(flag, lambda: _vectorized_coh_tmm_static(*args, pol="p"), lambda: _vectorized_coh_tmm_static(*args, pol="s"))


def vectorized_incoh_tmm(
    data: ArrayLike,
    material_distribution: ArrayLike,
    thickness_list: ArrayLike,
    coherent_layer_indices_forward: ArrayLike,
    incoherent_layer_indices_forward: ArrayLike,
    coherency_indices_forward: ArrayLike,
    coherent_layer_indices_backward: ArrayLike,
    coherency_indices_backward: ArrayLike,
    wavelengths: ArrayLike,
    angle_of_incidences: ArrayLike,
    polarization: ArrayLike,
):
    """
    This function is designed to vectorize the Transfer Matrix Method (TMM) calculations
    over two axes: wavelength and angle of incidence. The function uses the `jax.vmap`
    function to vectorize the `tmm_coh_single_wl_angle_point` function, which performs TMM
    calculations for a single combination of wavelength and angle of incidence. The first
    `vmap` maps over the wavelength axis, and the second `vmap` maps over the angle of
    incidence axis. The other inputs (`data`, `material_distribution`, `thickness_list`,
    and `polarization`) remain constant during the vectorized computation.

    Arguments:
    ----------
    data: ArrayLike
        A 2D array where each row corresponds to the refractive index (n) and extinction
        coefficient (k) data of a specific material. The first axis length is the number of
        materials, and the second axis is the length of the nk vs wavelength dataset for
        each material.

    material_distribution: ArrayLike
        An array of integers specifying the material index for each layer in the multilayer
        structure, including the incoming and outgoing medium. Its length is N + 2, where
        N is the number of thin-film layers.

    thickness_list: ArrayLike
        A 1D array of floats representing the physical thickness of each thin-film layer.
        Its length is N, corresponding to the N layers in the multilayer structure.

    coherent_layer_indices_forward: ArrayLike
        A 1D array of indices representing the layers that are considered coherent in the
        forward direction.

    incoherent_layer_indices_forward: ArrayLike
        A 1D array of indices representing the layers that are considered incoherent in the
        forward direction.

    coherency_indices_forward: ArrayLike
        A 1D array of indices specifying the layers where the coherence condition holds in the
        forward direction.

    coherent_layer_indices_backward: ArrayLike
        A 1D array of indices representing the layers that are considered coherent in the backward
        direction.

    coherency_indices_backward: ArrayLike
        A 1D array of indices specifying the layers (coh or incoh) where the coherence condition
        holds in the backward direction.

    wavelengths: ArrayLike
        The wavelengths of the light wave (in the same units as the nk data). This is used
        to calculate the optical properties for the specific wavelength.

    angle_of_incidences: ArrayLike
        The angles (in radians) of the incoming light with respect to the normal of the
        multilayer thin-film surface.

    polarization: ArrayLike
        Specifies the polarization state of the light wave. If `False`, the light is
        s-polarized (perpendicular to the plane of incidence), and if `True`, it is
        p-polarized (parallel to the plane of incidence).

    Returns:
    --------
        Tuple[jnp.ndarray, jnp.ndarray]: A tuple containing two arrays:
            - The first array represents the reflection coefficients.
            - The second array represents the transmission coefficients.
            Both arrays have indices corresponding to angle of incidence (first index) and wavelength (second index).
    """

    # Use `vmap` to vectorize `tmm_incoh_single_wl_angle_point` over wavelength and angle of incidence.
    # The first `vmap` applies vectorization across the angle_of_incidence axis (last dimension of the input array).
    # The second `vmap` applies vectorization across the wavelength axis (one level up in the input hierarchy).
    tmm_vmap = vmap(
        vmap(tmm_incoh_single_wl_angle_point, (None, None, None, None, None, None, None, None, 0, None, None)),
        (None, None, None, None, None, None, None, None, None, 0, None),
    )

    # Apply the vectorized function `tmm_vmap` to the input arguments and return the result.
    # `data`, `material_distribution`, `thickness_list`, and `polarization` remain constant during vectorized computation
    return tmm_vmap(
        data,
        material_distribution,
        thickness_list,
        coherent_layer_indices_forward,
        incoherent_layer_indices_forward,
        coherency_indices_forward,
        coherent_layer_indices_backward,
        coherency_indices_backward,
        wavelengths,
        angle_of_incidences,
        polarization,
    )


def tmm_coh(
    material_list: List[str], thickness_list: ArrayLike, wavelength_arr: ArrayLike, angle_of_incidences: ArrayLike, polarization: Text
) -> Tuple[Array, Array]:
    """
    Perform the Transfer Matrix Method (TMM) for coherent multilayer thin films.

    Arguments:
    ----------
        material_list (List[str]): A list of material names. Each material is identified by a string.
            Example: ["Air", "TiO2", "SiO2"]. These strings specify the materials in the multilayer thin film structure.
            The first and last materials in the list are typically assumed to be semi-infinite layers (e.g., Air, SiO2).

        thickness_list (jnp.ndarray): An array of thicknesses corresponding to the thin-film layers.
            Each element specifies the physical thickness of one layer. The order matches the materials in `material_list`.
            The thicknesses should be finite for thin-film layers and can be ignored for the semi-infinite layers.

        wavelength_arr (jnp.ndarray): An array of wavelengths (in meters) for which the simulation is performed.
            This array allows users to specify the range of wavelengths for analyzing the optical properties of the multilayer.

        angle_of_incidences (jnp.ndarray): An array of angles of incidence (in radians, from 0 to pi/2) at which the light interacts with the thin film structure.
            Each value represents a different incident angle, and the function calculates results for all specified angles.

        polarization (Text): The type of polarization of light, either "s" (s-polarization) or "p" (p-polarization).
            - "s" refers to perpendicular polarization with respect to the plane of incidence.
            - "p" refers to parallel polarization with respect to the plane of incidence.

    Returns:
    --------
        Tuple[jnp.ndarray, jnp.ndarray]: A tuple of two JAX arrays:
            - The first array is the reflectance (R) for the given polarization.
            - The second array is the transmittance (T) for the given polarization.
            Both arrays have shape (n_angles, n_wavelengths): the first index is the angle of incidence and the second index is the wavelength.
    """

    # Convert the material list into a set and a material distribution array
    # The material set contains unique materials, and the distribution describes how materials are layered.
    material_set, material_distribution = material_distribution_to_set(material_list)

    # Create the required material data, such as refractive index and extinction coefficient, for each material in the set.
    # This function retrieves optical properties needed for TMM calculations.
    data = create_data(material_set)

    # Check the polarization input. The string is static, so the coherent branch
    # passes it straight to the static twin (one program per polarization).
    if polarization not in ("s", "p"):
        # Raise an error if the polarization input is invalid.
        raise TypeError("The polarization can be 's' or 'p', not other parts. Correct it")

    # Apply the vectorized TMM function, which computes transmission and reflection coefficients
    # over the specified wavelengths and angles of incidence.
    # The computation leverages JAX for high-performance array operations.
    result = _vectorized_coh_tmm_static(data, material_distribution, thickness_list, wavelength_arr, angle_of_incidences, pol=polarization)

    # Return the calculated results, which include transmission and reflection coefficients.
    return result


def _check_not_both(coherency_list, incoherent):
    if incoherent is not None and coherency_list is not None:
        raise TypeError("pass either coherency_list (1 = incoherent) or incoherent (True = incoherent), not both")


def _incoherent_to_coherency_list(incoherent, n_layers: int):
    arr = np.asarray(incoherent)
    if arr.ndim != 1 or arr.shape[0] != n_layers:
        raise ValueError("incoherent must be a 1-D sequence with one flag per layer (same length as thickness_list)")
    ok = arr.dtype == bool or (np.issubdtype(arr.dtype, np.integer) and np.isin(arr, (0, 1)).all())
    if not ok:
        raise ValueError("incoherent can only contain True/False or 0/1")
    return jnp.asarray(arr, dtype=jnp.int32)


def _as_jax_array(x):
    if isinstance(x, jnp.ndarray):
        return x
    if isinstance(x, (np.ndarray, list)):
        try:
            arr = jnp.asarray(x)
        except (TypeError, ValueError):
            return x
        return arr if arr.ndim >= 1 else x
    return x


def _with_out_of_range(result, outside_mask, out_of_range):
    """Apply the ``"nan"`` policy to both outputs, wavelength column by column.

    ``result`` is ``(R, T)`` with shape ``(n_angles, n_wl)``; the mask is
    ``(n_wl,)``.  The default and ``"clamp"`` paths never reach the ``where``, so
    their numbers are untouched.
    """
    if out_of_range != "nan" or outside_mask is None or not np.any(outside_mask):
        return result
    mask = jnp.asarray(outside_mask)[None, :]
    return tuple(jnp.where(mask, jnp.nan, value) for value in result)


def _validate_tmm_inputs(material_list, thickness_list, wavelength_arr, angle_of_incidences, coherency_list, polarization, incoherent=None):
    """Pure input checks shared by ``tmm()`` and ``thickness_sensitivity()``.

    Converts ``thickness_list``, ``wavelength_arr`` and ``angle_of_incidences``
    (API-02), validates every legacy input and resolves ``incoherent`` into a
    ``coherency_list`` (API-01). The checks are the legacy ``tmm()`` checks,
    moved verbatim: same order, same messages. No I/O and no table loading
    here; ``tmm()`` keeps those. Returns the three converted arrays and the
    resolved ``coherency_list``.
    """
    thickness_list = _as_jax_array(thickness_list)
    wavelength_arr = _as_jax_array(wavelength_arr)
    angle_of_incidences = _as_jax_array(angle_of_incidences)

    # --- material_list ---
    if not isinstance(material_list, list):
        raise TypeError("material_list must be a list of material names")
    if not material_list:
        raise ValueError("material_list cannot be empty")
    if not all(isinstance(m, str) for m in material_list):
        raise TypeError("all elements of material_list must be strings")

    # --- thickness_list ---
    if not isinstance(thickness_list, jnp.ndarray):
        raise TypeError("thickness_list must be a jax array")
    if thickness_list.shape[0] != (len(material_list) - 2):
        raise ValueError("thickness_list length must match material_list length minus two")
    if np.any(thickness_list <= 0):
        raise ValueError("all thickness values must be positive and nonzero")

    if incoherent is not None:
        coherency_list = _incoherent_to_coherency_list(incoherent, thickness_list.shape[0])

    # --- wavelength_arr ---
    if not isinstance(wavelength_arr, jnp.ndarray):
        raise TypeError("wavelength_arr must be a jax array")
    if np.any(wavelength_arr <= 0):
        raise ValueError("wavelength values must be positive")

    # --- angle_of_incidences ---
    if not isinstance(angle_of_incidences, jnp.ndarray):
        raise TypeError("angle_of_incidences must be a jax array")
    if np.any((angle_of_incidences < 0) | (angle_of_incidences > (jnp.pi / 2))):
        raise ValueError("angles of incidence must be between 0 degree and 90 degree")

    # --- coherency_list ---
    if coherency_list is not None:
        if not isinstance(coherency_list, jnp.ndarray):
            raise TypeError("coherency_list must be a jnp.ndarray")
        if len(coherency_list) != len(thickness_list):
            raise ValueError("coherency list must have the same length as thickness list")
        if not all(x in [0, 1] for x in coherency_list.tolist()):
            raise ValueError("coherency_list can only contain 0 and 1")

    # --- polarization ---
    if polarization not in ("s", "p"):
        raise ValueError("polarization must be s or p")

    return thickness_list, wavelength_arr, angle_of_incidences, coherency_list


def tmm(
    material_list: List[str],
    thickness_list: ArrayLike,
    wavelength_arr: ArrayLike,
    angle_of_incidences: ArrayLike,
    coherency_list: ArrayLike = None,
    polarization: Text = "s",
    *,
    incoherent: ArrayLike = None,
    out_of_range: Text = None,
    method: Text = "transfer",
) -> Tuple[Array, Array]:
    """
    Perform the Transfer Matrix Method (TMM) for multilayer thin films.

    Arguments:
    ----------
        material_list (List[str]): A list of material names. Each material is identified by a string.
        thickness_list (ArrayLike): Layer thicknesses in metres. May be a JAX array, a NumPy array or a list.
        wavelength_arr (ArrayLike): Wavelengths in metres. May be a JAX array, a NumPy array or a list.
        angle_of_incidences (ArrayLike): Angles of incidence in radians (from 0 to pi/2). May be a JAX array, a NumPy array or a list.
            Numbers or Material objects are not accepted here; use `tmmax.make_stack` for those.
        coherency_list (ArrayLike): An array that specifies the coherency (whether the layer is coherent or incoherent); 1 marks an incoherent layer and 0 a coherent layer. Legacy name, still fully supported. 1 = incoherent.
        polarization (Text): The type of polarization ('s' for s-polarized or 'p' for p-polarized).
        incoherent (ArrayLike): keyword-only. True = incoherent. One flag per finite layer. Do not pass both. The mask is static data; passing a traced value raises.
        out_of_range (Text): keyword-only. What to do when a wavelength is outside a
            material's data table: None (default) keeps the clamped numbers and warns
            once per calling line, 'clamp' is silent, 'error' raises ValueError and
            'nan' puts NaN in those wavelength columns. A wavelength exactly at a
            table end is inside. The 'error' and 'nan' policies need concrete
            wavelengths.
        method (Text): keyword-only. "transfer" (default) is the transfer matrix of tmmax 1.x with
            unchanged results. "stable" solves the same stack with the core of `tmmax.spectrum`, which
            stays accurate for thick absorbing layers, many layers and near the critical angle.


    Returns:
    ----------
        Tuple[ArrayLike, ArrayLike]: A tuple containing two arrays:
            - The first array is the reflectance (R).
            - The second array is the transmittance (T).
            Both arrays have shape (n_angles, n_wavelengths): the first index is the angle of incidence and the second index is the wavelength.
    """

    _check_not_both(coherency_list, incoherent)

    # The new policy is an edge-only choice, read in Python before any kernel runs.
    # Only old messages are frozen; this one may be new.
    if out_of_range not in (None, "clamp", "error", "nan"):
        raise ValueError(f"out_of_range must be None, 'clamp', 'error' or 'nan', not {out_of_range!r}")

    if method not in ("transfer", "stable"):
        raise ValueError(f"method must be 'transfer' or 'stable', got {method!r}")

    # A traced wavelength has no concrete values, so the strict policies cannot be
    # honoured: reject them here with a message that names the policy.
    wavelength_is_traced = isinstance(wavelength_arr, Tracer)
    if wavelength_is_traced and out_of_range in ("error", "nan"):
        raise ValueError(
            f"out_of_range={out_of_range!r} needs concrete wavelengths; "
            "wavelength_arr is a JAX tracer (tmm is being traced by jit, vmap or "
            "grad). Pass a concrete array outside the transform."
        )

    # -------------------------------------------------------------------------
    # Input Validation
    # -------------------------------------------------------------------------

    thickness_list, wavelength_arr, angle_of_incidences, coherency_list = _validate_tmm_inputs(
        material_list, thickness_list, wavelength_arr, angle_of_incidences, coherency_list, polarization, incoherent
    )

    # Convert the material list into a set and a material distribution array
    # The material set contains unique materials, and the distribution describes how materials are layered.
    material_set, material_distribution = material_distribution_to_set(material_list)

    # Create the required material data, such as refractive index and extinction coefficient, for each material in the set.
    # This function retrieves optical properties needed for TMM calculations.
    data = create_data(material_set)

    # The table range is static, concrete host data: first and last wavelength of
    # each padded table (the padding repeats the last column, so data[i,0,-1] is
    # still the true last wavelength).  Only concrete wavelengths can be checked;
    # under jit/vmap/grad the default and "clamp" stay on the old path.
    outside_mask = None
    if not wavelength_is_traced and out_of_range in (None, "error", "nan"):
        table_ranges_m = np.column_stack((np.asarray(data[:, 0, 0]), np.asarray(data[:, 0, -1])))
        outside_mask = check_range(
            material_set,
            table_ranges_m,
            np.asarray(wavelength_arr),
            policy=out_of_range,
        )

    if method == "stable":
        from .compat.legacy_bridge import tmm_via_core

        result = tmm_via_core(material_list, thickness_list, wavelength_arr, angle_of_incidences, coherency_list, polarization)
        return _with_out_of_range(result, outside_mask, out_of_range)

    # The polarization string is already validated above and is static, so the
    # coherent branches pass it straight to the static twin.
    if coherency_list == None:
        # If the multilayer structure is fully coherent, use the vectorized coherent TMM function.
        result = _vectorized_coh_tmm_static(data, material_distribution, thickness_list, wavelength_arr, angle_of_incidences, pol=polarization)
        # Return the result (tuple of reflection and transmission coefficients).
        return _with_out_of_range(result, outside_mask, out_of_range)

    # Identify coherent and incoherent layer indices for the forward direction.
    coherent_groups_forward, incoherent_indices_forward, coherency_indices_forward = find_coh_and_incoh_indices(coherency_list)

    # Identify coherent and incoherent layer indices for the backward direction (reverse of the coherency list).
    coherent_groups_backward, _, coherency_indices_backward = find_coh_and_incoh_indices(jnp.flip(coherency_list))

    # Check if the multilayer film is fully coherent (i.e., only 2 incoherent layers).
    if len(incoherent_indices_forward) == 2:
        # If the multilayer structure is fully coherent, use the vectorized coherent TMM function.
        result = _vectorized_coh_tmm_static(data, material_distribution, thickness_list, wavelength_arr, angle_of_incidences, pol=polarization)
        # Return the result (tuple of reflection and transmission coefficients).
        return _with_out_of_range(result, outside_mask, out_of_range)
    else:
        # If the multilayer structure is not fully coherent, use the vectorized incoherent TMM function.
        polarization = jnp.array([polarization == "p"], dtype=bool)
        result = vectorized_incoh_tmm(
            data=data,
            material_distribution=material_distribution,
            thickness_list=thickness_list,
            coherent_layer_indices_forward=coherent_groups_forward,
            incoherent_layer_indices_forward=incoherent_indices_forward,
            coherency_indices_forward=coherency_indices_forward,
            coherent_layer_indices_backward=coherent_groups_backward,
            coherency_indices_backward=coherency_indices_backward,
            wavelengths=wavelength_arr,
            angle_of_incidences=angle_of_incidences,
            polarization=polarization,
        )
        # Return the result (tuple of reflection and transmission coefficients).
        return _with_out_of_range(result, outside_mask, out_of_range)
