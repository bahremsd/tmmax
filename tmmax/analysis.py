from typing import List, Text, Union

import jax.numpy as jnp  # jax's numpy library we will use for all general mathematical operations
from jax.random import (  # Importing random functions from JAX: PRNGKey for random number generator key, split for splitting keys, normal for normal distribution, and choice for random sampling
    PRNGKey,
    choice,
    normal,
    split,
)
from jax.typing import ArrayLike  # JAX type hint for array-like objects (supports numpy, JAX arrays, etc.)

from .tmm import _check_not_both, _validate_tmm_inputs, tmm


def generate_random_deviated_thicknesses(
    key: ArrayLike, thicknesses: ArrayLike, thickness_deviation_list: ArrayLike, sensitivity_analysis_sample_num: Union[int, ArrayLike]
):
    """
    Generate deposition thickness samples with random deviations from the target thicknesses.

    The sampler is odd, and it is kept unchanged for backward compatibility:
    results computed with earlier versions must keep reproducing exactly.
    For ``N = sensitivity_analysis_sample_num`` samples and ``L = len(thicknesses)``
    layers it does, in order:

    1. ``key1, _ = split(key)``; ``z = normal(key1, (N, L))``.
    2. ``u = (z - z.min()) / (z.max() - z.min())``, with the minimum and maximum
       taken over the WHOLE matrix, so ``u`` lies in [0, 1].
    3. ``key2, _ = split(key1)``; ``s = choice(key2, [-1, 1], (N, L))``: a random
       sign per entry.
    4. ``ratio = 1 + u * s * pct / 100`` with ``pct = thickness_deviation_list``
       (percent, shape ``(L,)``); row 0 is then forced to 1 (the nominal stack).
    5. ``deviated_samples = ratio * thicknesses``.

    Normal draws cluster in the middle, so ``u`` is mostly near 0.5; with the
    random sign the thickness error is therefore mostly near +/- half of ``pct``
    and rarely near zero (bimodal). ``pct`` is a maximum deviation in percent,
    NOT a standard deviation.

    Arguments:
        - key (jax.Array): The random key to initialize the random number generation.
        - thicknesses (jax.Array): A 1D array of desired target thickness values in metres,
            one per finite layer in the thin film.
        - thickness_deviation_list (jax.Array): A 1D array of maximum deviations in percent
            (not a standard deviation), one per layer. Must be a JAX or NumPy array: a Python
            list fails with a TypeError, because the code computes
            ``thickness_deviation_list / 100``.
        - sensitivity_analysis_sample_num (int or jax.Array): The number of deposition
            thickness samples to generate. Row 0 is the nominal stack, so only
            ``N - 1`` rows are actually perturbed. A Python int is expected.

    Return:
        - deviated_samples (jax.Array): A 2D array with shape (sensitivity_analysis_sample_num, len(thicknesses)),
            where each row corresponds to a set of deposition thicknesses in metres considering the random deviations:
            row 0 is the nominal stack, every other row lies within +/- ``pct`` percent of the
            nominal thickness, layer by layer.

    Note:
        The drawn numbers depend on the JAX PRNG implementation flag
        ``jax_threefry_partitionable`` (default True in the installed JAX; older JAX
        had False) and on the dtype of ``normal`` (x32 or x64, i.e.
        ``jax_enable_x64``). For new work use the MFG-03 engine instead.
    """

    # Split the key for subkey generation to ensure random operations are independent
    key, _ = split(key)

    # Generate random deviation samples following a normal distribution. Each deviation is for each thickness value.
    deviation_samples = normal(key, (sensitivity_analysis_sample_num, len(thicknesses)))

    # Normalize the deviation samples to the range [0, 1]
    normalized_deviation_samples = (deviation_samples - jnp.min(deviation_samples)) / (jnp.max(deviation_samples) - jnp.min(deviation_samples))

    # Generate new subkey to ensure randomness for the next operation
    key, _ = split(key)

    # Randomly choose whether the deviation is positive (+1) or negative (-1)
    over_or_under_deposition = choice(key, a=jnp.array([-1, 1]), shape=(sensitivity_analysis_sample_num, len(thicknesses)))

    # Calculate the ratio matrix by combining normalized deviations with the direction of deviation and the percentage
    ratio_matrix = 1 + (normalized_deviation_samples * over_or_under_deposition * (thickness_deviation_list / 100))
    ratio_matrix = ratio_matrix.at[0, :].set(jnp.ones(len(thicknesses)))

    # Multiply the ratio matrix by the thickness values to generate the final deposition samples
    deviated_samples = ratio_matrix * thicknesses

    # Return the final generated deposition samples
    return deviated_samples


def thickness_sensitivity(
    material_list: List[str],
    thickness_list: ArrayLike,
    thickness_deviation_list: ArrayLike,
    wavelength_arr: ArrayLike,
    angle_of_incidences: ArrayLike,
    coherency_list: ArrayLike = None,
    polarization: Text = "s",
    sensitivity_analysis_sample_num: Union[int, ArrayLike] = 20,
    seed: int = 1903,
    *,
    incoherent: ArrayLike = None,
):
    """
    Quantifies the sensitivity of the optical response of a multilayer thin-film stack
    to random deviations in layer thicknesses using the Transfer Matrix Method (TMM).

    For each of the ``sensitivity_analysis_sample_num`` (``N``) samples the layer
    thicknesses are perturbed by :func:`generate_random_deviated_thicknesses`
    (see its docstring for the exact five-step recipe): row 0 is the nominal
    stack, every other row lies within +/- ``thickness_deviation_list`` percent
    of the nominal thickness, layer by layer. The returned value is the mean
    over ALL ``N`` samples of ``|R(sample) - R(nominal)|`` (same for ``T``).
    Because the nominal sample contributes exactly zero but is counted in the
    divisor, the result is ``(N - 1) / N`` of the mean over the perturbed
    samples.

    ``thickness_deviation_list`` is a maximum deviation in percent per layer,
    not a standard deviation, and the per-layer error is bimodal: it is mostly
    near +/- half of the maximum and rarely near zero.

    The thickness samples are JAX random numbers drawn from ``seed``, so the
    exact outputs depend on the JAX PRNG implementation flag
    ``jax_threefry_partitionable`` and on the dtype of the draws (x32 or x64,
    i.e. ``jax_enable_x64``). For production-grade tolerancing see MFG-02 and
    MFG-03; for new work use the MFG-03 engine.

    Parameters
    ----------
    material_list : List[str]
        A list of material names defining the layer sequence from incident medium to substrate.

    thickness_list : ArrayLike
        An array specifying the nominal thickness (in metres) of each finite layer.

    thickness_deviation_list : ArrayLike
        An array of the same length as `thickness_list` specifying the maximum deviation
        in percent (not a standard deviation) allowed for each layer's thickness during
        perturbation. Must be a JAX or NumPy array: a Python list fails with a TypeError
        inside the sampler, which computes ``thickness_deviation_list / 100``.

    wavelength_arr : ArrayLike
        A 1D array of wavelengths (in metres)
        over which the sensitivity analysis is to be performed.

    angle_of_incidences : ArrayLike
        A 1D array of incidence angles (in radians, from 0 to pi/2) to be evaluated.

    coherency_list : ArrayLike, optional
        Specifies which layers are optically coherent or incoherent: 1 marks an
        incoherent layer and 0 a coherent layer. If None, all layers are assumed
        to be coherent. Legacy name, still fully supported. 1 = incoherent.

    polarization : Text, optional
        Type of polarization for the incoming wave. Must be 's' for s-polarized
        or 'p' for p-polarized light. Default is 's'.

    sensitivity_analysis_sample_num : Union[int, ArrayLike], optional
        Number of thickness samples (``N``) to generate for the deviation analysis;
        row 0 is the nominal stack, so ``N - 1`` samples are perturbed and the
        result carries the ``(N - 1) / N`` factor described above. A Python int is
        expected. Default is 20.

    seed : int, optional
        Random seed used for reproducibility in sampling thickness perturbations.
        Default is 1903.

    incoherent : ArrayLike, optional
        keyword-only. True = incoherent. One flag per finite layer. Do not pass both.
        The mask is static data; passing a traced value raises.

    Returns
    -------
    R_deviation : Array
        The average absolute deviation in reflectance over the ``N`` samples,
        with shape (n_angles, n_wavelengths): the first index is the angle of
        incidence and the second the wavelength.

    T_deviation : Array
        The average absolute deviation in transmittance over the ``N`` samples,
        with the same shape (n_angles, n_wavelengths).
    """

    _check_not_both(coherency_list, incoherent)

    # Initialize random key for reproducible sampling using JAX's PRNG.
    key = PRNGKey(seed)

    # Generate multiple perturbed thickness profiles by applying controlled random noise
    # to the nominal thicknesses, respecting each layer's specified deviation.
    deviated_samples = generate_random_deviated_thicknesses(
        key=key,
        thicknesses=thickness_list,
        thickness_deviation_list=thickness_deviation_list,
        sensitivity_analysis_sample_num=sensitivity_analysis_sample_num,
    )

    # Validate the shared inputs once, before the first tmm() call. This is the
    # same helper tmm() uses, so the errors, their messages and their order are
    # identical to tmm()'s; the return value (the converted arrays) is ignored
    # because every tmm() call below converts and validates again itself.
    _validate_tmm_inputs(material_list, thickness_list, wavelength_arr, angle_of_incidences, coherency_list, polarization, incoherent)

    # Compute the baseline (ground truth) reflectance and transmittance
    # using the nominal thickness values.
    R_gtruth, T_truth = tmm(
        material_list=material_list,
        thickness_list=thickness_list,
        wavelength_arr=wavelength_arr,
        angle_of_incidences=angle_of_incidences,
        coherency_list=coherency_list,
        polarization=polarization,
        incoherent=incoherent,
    )

    # Initialize cumulative deviation arrays with zeros.
    R_deviation = jnp.zeros_like(R_gtruth)
    T_deviation = jnp.zeros_like(T_truth)

    # Loop over the generated perturbed samples to assess the sensitivity
    for i in range(sensitivity_analysis_sample_num):
        # Compute reflectance and transmittance for the current perturbed sample.
        R_sample, T_sample = tmm(
            material_list=material_list,
            thickness_list=deviated_samples.at[i].get(),
            wavelength_arr=wavelength_arr,
            angle_of_incidences=angle_of_incidences,
            coherency_list=coherency_list,
            polarization=polarization,
            incoherent=incoherent,
        )

        # Accumulate the absolute deviations from the ground truth.
        R_deviation += jnp.abs(R_gtruth - R_sample)
        T_deviation += jnp.abs(T_truth - T_sample)

    # Normalize the cumulative deviations to compute the average over all samples.
    R_deviation = jnp.true_divide(R_deviation, sensitivity_analysis_sample_num)
    T_deviation = jnp.true_divide(T_deviation, sensitivity_analysis_sample_num)

    # Return the averaged reflectance and transmittance deviations.
    return R_deviation, T_deviation
