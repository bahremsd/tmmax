"""Tests for ``tmmax/analysis.py`` (MFG-01): the thickness sampler, the pinned
function goldens, loop equivalence with an explicit ``tmm()`` loop, the (N-1)/N
divisor and error parity with the legacy ``tmm()`` checks.

Expected values never come from running the code under test:
- the sampler golden rebuilds the five-step recipe of the MFG-01 guide
  (section 3) directly with ``jax.random`` calls;
- the error-parity messages are copied verbatim from the baseline source
  (``git show 72617e8:tmmax/tmm.py``, the checks the guide calls L661-700),
  not from the shared helper;
- the loop-equivalence and divisor tests rebuild the result with public
  ``tmm()`` on the same pinned samples, so no incoherent numbers are frozen.
"""

import inspect

import jax.numpy as jnp
import numpy as np
import pytest
from _contract import assert_golden, x64_enabled
from golden.cases import CASES_BY_ID
from golden.runners import run_case
from numpy.testing import assert_array_equal

import tmmax.analysis as analysis
from tmmax.analysis import generate_random_deviated_thicknesses, thickness_sensitivity
from tmmax.tmm import tmm

SEED = 1903

# Sampler golden (guide section 9): fixed key, 4 thicknesses, pct, N=6.
SAMPLER_THICKNESSES = [100e-9, 200e-9, 150e-9, 250e-9]
SAMPLER_PCT = [2.0, 3.0, 4.0, 2.0]
SAMPLER_N = 6

# Loop equivalence and divisor: a small 3-layer stack. The SAMPLES are
# hand-written literals: row 0 is the nominal stack, the other rows lie within
# +/- DEVIATIONS percent of the nominal thickness, layer by layer.
STACK_MATERIALS = ["Air", "TiO2", "SiO2", "TiO2", "Air"]
STACK_THICKNESS = jnp.asarray([100e-9, 150e-9, 120e-9])
DEVIATIONS = jnp.asarray([2.0, 3.0, 4.0])
WAVELENGTHS = jnp.asarray([550e-9, 650e-9])
ANGLES = jnp.asarray([0.0, 0.3])
STACK_COHERENCY = jnp.asarray([0, 1, 0])
EQ_SAMPLES = [
    [100e-9, 150e-9, 120e-9],
    [101.0e-9, 148.5e-9, 122.4e-9],
    [99.0e-9, 151.5e-9, 118.0e-9],
    [100.5e-9, 146.0e-9, 121.0e-9],
]


def _recipe_samples(seed, thicknesses, pct, n):
    """Independent oracle: the five-step recipe of the MFG-01 guide, section 3,
    rebuilt directly with jax.random (never via the code under test)."""
    from jax.random import PRNGKey, choice, normal, split

    key = PRNGKey(seed)
    key, _ = split(key)
    z = normal(key, (n, len(thicknesses)))
    u = (z - jnp.min(z)) / (jnp.max(z) - jnp.min(z))
    key, _ = split(key)
    sign = choice(key, a=jnp.array([-1, 1]), shape=(n, len(thicknesses)))
    ratio = 1 + (u * sign * (jnp.asarray(pct) / 100))
    ratio = ratio.at[0, :].set(jnp.ones(len(thicknesses)))
    return ratio * jnp.asarray(thicknesses)


def _run_pinned(monkeypatch, samples, **kwargs):
    """thickness_sensitivity with the sampler replaced by fixed SAMPLES.

    The name is patched inside ``tmmax.analysis`` because
    ``thickness_sensitivity`` looks it up in its own module.
    """
    pinned = jnp.asarray(samples)
    monkeypatch.setattr(analysis, "generate_random_deviated_thicknesses", lambda **kw: pinned)
    return thickness_sensitivity(**kwargs)


def _loop_reference(samples, *, coherency_list=None, incoherent=None, polarization="s"):
    """Rebuild the result with an explicit loop over public ``tmm()``."""
    n = len(samples)
    R_g, T_g = tmm(
        STACK_MATERIALS,
        STACK_THICKNESS,
        WAVELENGTHS,
        ANGLES,
        coherency_list=coherency_list,
        polarization=polarization,
        incoherent=incoherent,
    )
    R_acc = jnp.zeros_like(R_g)
    T_acc = jnp.zeros_like(T_g)
    for i in range(n):
        R_s, T_s = tmm(
            STACK_MATERIALS,
            jnp.asarray(samples[i]),
            WAVELENGTHS,
            ANGLES,
            coherency_list=coherency_list,
            polarization=polarization,
            incoherent=incoherent,
        )
        R_acc = R_acc + jnp.abs(R_g - R_s)
        T_acc = T_acc + jnp.abs(T_g - T_s)
    return jnp.true_divide(R_acc, n), jnp.true_divide(T_acc, n)


# ---------------------------------------------------------------------------
# Sampler golden and properties
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_threefry_partitionable():
    """Restore the previous ``jax_threefry_partitionable`` value afterwards."""
    import jax

    old = jax.config.jax_threefry_partitionable
    yield
    jax.config.update("jax_threefry_partitionable", old)


@pytest.mark.parametrize("partitionable", [True, False])
def test_sampler_matches_documented_recipe(partitionable, restore_threefry_partitionable):
    """The sampler draws exactly the documented five-step recipe, under both
    values of the JAX PRNG flag ``jax_threefry_partitionable``."""
    import jax

    jax.config.update("jax_threefry_partitionable", partitionable)
    actual = generate_random_deviated_thicknesses(
        key=jax.random.PRNGKey(SEED),
        thicknesses=jnp.asarray(SAMPLER_THICKNESSES),
        thickness_deviation_list=jnp.asarray(SAMPLER_PCT),
        sensitivity_analysis_sample_num=SAMPLER_N,
    )
    expected = _recipe_samples(SEED, SAMPLER_THICKNESSES, SAMPLER_PCT, SAMPLER_N)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5)


# Rows drawn by the BASELINE sampler (commit 72617e8 = GitHub master dc4b904)
# for the inputs above, printed with repr at full precision by running that
# commit's generate_random_deviated_thicknesses in a separate worktree, under
# each combination of the jax_threefry_partitionable flag (True, False) and
# the x64 flag (float32 and float64 draws). They are stored literals, not
# output of this branch's code: unlike the recipe oracle above, which reuses
# the same JAX calls, this detects a change in JAX's PRNG itself
# (guide pitfall 5: a PRNG golden breaking on a new JAX release is a feature).
_STORED_ROWS = {
    # (x64, jax_threefry_partitionable)
    (False, True): [
        [1.0000000116860974e-07, 2.0000000233721948e-07, 1.500000053056283e-07, 2.499999993688107e-07],
        [9.955695645658125e-08, 1.973697578705469e-07, 1.500000053056283e-07, 2.5134102088486543e-07],
        [9.931798672369041e-08, 1.983140123229532e-07, 1.5149349508192245e-07, 2.550000033352262e-07],
        [1.0074515444102872e-07, 2.039993773905735e-07, 1.5405436215587542e-07, 2.4965333977888804e-07],
        [9.842757009437264e-08, 1.9842883602905204e-07, 1.5275099940481596e-07, 2.489067867372796e-07],
        [1.0132661998341064e-07, 2.0054834237726027e-07, 1.5273022313522233e-07, 2.519928443689423e-07],
    ],
    (False, False): [
        [1.0000000116860974e-07, 2.0000000233721948e-07, 1.500000053056283e-07, 2.499999993688107e-07],
        [9.945320300630556e-08, 2.042371818333777e-07, 1.478225755136009e-07, 2.528879008423246e-07],
        [9.8000001003129e-08, 1.9954426022650296e-07, 1.4845117846107314e-07, 2.5268144554502214e-07],
        [1.0168191266757276e-07, 1.962853986015034e-07, 1.500000053056283e-07, 2.5285908122896217e-07],
        [1.0094288427353604e-07, 2.0107100340283068e-07, 1.4430301575885096e-07, 2.4539917831134517e-07],
        [1.0103524772375749e-07, 1.963719569175737e-07, 1.505045332805821e-07, 2.5461301333962183e-07],
    ],
    (True, True): [
        [1e-07, 2e-07, 1.5e-07, 2.5e-07],
        [1.0069160429789869e-07, 2.002661666230042e-07, 1.5187145925319966e-07, 2.4818609925777186e-07],
        [1.0061432704314476e-07, 1.9400718028870355e-07, 1.5488116541928542e-07, 2.5335794985449447e-07],
        [1.0189641646586673e-07, 1.9444441213898548e-07, 1.463084044099761e-07, 2.4695145878231436e-07],
        [1.0059244736365522e-07, 2e-07, 1.5327811612297577e-07, 2.5281196263799985e-07],
        [1.0025488993911595e-07, 2.016910306465625e-07, 1.56e-07, 2.4951338665471673e-07],
    ],
    (True, False): [
        [1e-07, 2e-07, 1.5e-07, 2.5e-07],
        [1.0119520945040774e-07, 2.0285039530154976e-07, 1.4836858997650147e-07, 2.4856191608245e-07],
        [1.0036665561759334e-07, 2.0171753379651432e-07, 1.5172174286593936e-07, 2.5401806191889316e-07],
        [1.0101345518590236e-07, 2.0221818915229786e-07, 1.4586157828920107e-07, 2.456340139664324e-07],
        [9.941190166941217e-08, 1.9599458601580768e-07, 1.5394352679086237e-07, 2.529890072462846e-07],
        [1.0039986571817629e-07, 2.0472299424579655e-07, 1.5399165778372115e-07, 2.5e-07],
    ],
}


@pytest.mark.parametrize("partitionable", [True, False])
def test_sampler_matches_stored_rows(partitionable, restore_threefry_partitionable):
    """The sampler reproduces the rows stored from the BASELINE sampler
    (dc4b904) for the same key, thicknesses, pct and N, with rtol=1e-5, under
    both values of jax_threefry_partitionable and in x32 and x64. This catches
    a change in JAX's PRNG itself, which the recipe oracle cannot."""
    import jax

    jax.config.update("jax_threefry_partitionable", partitionable)
    actual = generate_random_deviated_thicknesses(
        key=jax.random.PRNGKey(SEED),
        thicknesses=jnp.asarray(SAMPLER_THICKNESSES),
        thickness_deviation_list=jnp.asarray(SAMPLER_PCT),
        sensitivity_analysis_sample_num=SAMPLER_N,
    )
    stored = np.asarray(_STORED_ROWS[(x64_enabled(), partitionable)])
    np.testing.assert_allclose(np.asarray(actual), stored, rtol=1e-5)


def test_sampler_properties():
    """Row 0 is the nominal stack, shape (N, L), |ratio - 1| <= pct/100 per
    layer, and the same key gives the same output."""
    import jax

    key = jax.random.PRNGKey(SEED)
    samples = generate_random_deviated_thicknesses(
        key=key,
        thicknesses=jnp.asarray(SAMPLER_THICKNESSES),
        thickness_deviation_list=jnp.asarray(SAMPLER_PCT),
        sensitivity_analysis_sample_num=SAMPLER_N,
    )
    as_numpy = np.asarray(samples)
    assert as_numpy.shape == (SAMPLER_N, len(SAMPLER_THICKNESSES))
    # Row 0 is nominal, exactly (the same values and dtype as the input).
    assert_array_equal(as_numpy[0], np.asarray(jnp.asarray(SAMPLER_THICKNESSES)))
    # Per layer the error stays inside the percent maximum. The bound itself is
    # exact (u lies in [0, 1]), but reading the ratio back as samples/thicknesses
    # rounds through ``1 + u*s*pct/100`` and the division, which can exceed the
    # bound by less than one machine epsilon; allow a few epsilons for that.
    eps = np.finfo(as_numpy.dtype).eps
    ratio = as_numpy / np.asarray(jnp.asarray(SAMPLER_THICKNESSES))
    assert np.all(np.abs(ratio - 1.0) <= np.asarray(SAMPLER_PCT) / 100.0 * (1.0 + 4.0 * eps))
    # The same key reproduces the same draws.
    again = generate_random_deviated_thicknesses(
        key=jax.random.PRNGKey(SEED),
        thicknesses=jnp.asarray(SAMPLER_THICKNESSES),
        thickness_deviation_list=jnp.asarray(SAMPLER_PCT),
        sensitivity_analysis_sample_num=SAMPLER_N,
    )
    assert_array_equal(np.asarray(again), as_numpy)


# ---------------------------------------------------------------------------
# Function golden (T1 on the recording platform, T2 across JAX versions)
# ---------------------------------------------------------------------------

GOLDEN_CASES = ("thickness_sensitivity_coherent_s", "thickness_sensitivity_coherent_p")


@pytest.mark.golden
@pytest.mark.skipif(
    x64_enabled(),
    reason="golden files were recorded with x64 off; x64 golden files come with FIX-01",
)
@pytest.mark.parametrize("case_id", GOLDEN_CASES)
def test_function_golden(case_id):
    """The pinned-sample cases of step 1, compared through the TEST-01 harness.

    The golden data for these two cases is recorded by the owner from the
    baseline sources (``tools/regen_golden.py --source <baseline>``); until
    that happens this test fails with missing data, which is expected.
    """
    outputs = run_case(CASES_BY_ID[case_id])
    assert_golden(case_id, outputs)


# ---------------------------------------------------------------------------
# Loop equivalence (exact) and the (N-1)/N divisor
# ---------------------------------------------------------------------------

_VARIANTS = {
    "coherent": dict(coherency_list=None),
    "coherency_list": dict(coherency_list=STACK_COHERENCY),
    "incoherent": dict(incoherent=STACK_COHERENCY),
}


@pytest.mark.parametrize("polarization", ["s", "p"])
@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_loop_equivalence(polarization, variant, monkeypatch):
    """thickness_sensitivity equals an explicit loop over public tmm() on the
    same pinned samples, exactly, coherent and incoherent, s and p."""
    kwargs = dict(
        material_list=STACK_MATERIALS,
        thickness_list=STACK_THICKNESS,
        thickness_deviation_list=DEVIATIONS,
        wavelength_arr=WAVELENGTHS,
        angle_of_incidences=ANGLES,
        polarization=polarization,
        sensitivity_analysis_sample_num=len(EQ_SAMPLES),
        seed=SEED,
    )
    kwargs.update(_VARIANTS[variant])
    actual = _run_pinned(monkeypatch, EQ_SAMPLES, **kwargs)
    expected = _loop_reference(EQ_SAMPLES, polarization=polarization, **_VARIANTS[variant])
    # The pinned perturbations must actually move R and T, so the comparison
    # cannot pass vacuously.
    assert np.any(np.asarray(actual[0]) != 0)
    assert np.any(np.asarray(actual[1]) != 0)
    assert_array_equal(np.asarray(actual[0]), np.asarray(expected[0]))
    assert_array_equal(np.asarray(actual[1]), np.asarray(expected[1]))


def test_divisor_n1_returns_exact_zeros(monkeypatch):
    """N = 1 pins the only sample to the nominal stack, so the mean absolute
    deviation is exactly zero."""
    actual = _run_pinned(
        monkeypatch,
        [list(np.asarray(STACK_THICKNESS))],
        material_list=STACK_MATERIALS,
        thickness_list=STACK_THICKNESS,
        thickness_deviation_list=DEVIATIONS,
        wavelength_arr=WAVELENGTHS,
        angle_of_incidences=ANGLES,
        polarization="s",
        sensitivity_analysis_sample_num=1,
        seed=SEED,
    )
    assert np.all(np.asarray(actual[0]) == 0.0)
    assert np.all(np.asarray(actual[1]) == 0.0)


def test_divisor_counts_the_nominal_sample(monkeypatch):
    """For N = 4 the result is the sum over the 3 perturbed samples divided by
    4: the nominal sample adds zero but is counted in the divisor."""
    actual = _run_pinned(
        monkeypatch,
        EQ_SAMPLES,
        material_list=STACK_MATERIALS,
        thickness_list=STACK_THICKNESS,
        thickness_deviation_list=DEVIATIONS,
        wavelength_arr=WAVELENGTHS,
        angle_of_incidences=ANGLES,
        polarization="s",
        sensitivity_analysis_sample_num=len(EQ_SAMPLES),
        seed=SEED,
    )
    R_g, T_g = tmm(
        STACK_MATERIALS,
        STACK_THICKNESS,
        WAVELENGTHS,
        ANGLES,
        polarization="s",
    )
    R_sum = jnp.zeros_like(R_g)
    T_sum = jnp.zeros_like(T_g)
    for row in EQ_SAMPLES[1:]:
        R_s, T_s = tmm(
            STACK_MATERIALS,
            jnp.asarray(row),
            WAVELENGTHS,
            ANGLES,
            polarization="s",
        )
        R_sum = R_sum + jnp.abs(R_g - R_s)
        T_sum = T_sum + jnp.abs(T_g - T_s)
    expected_R = jnp.true_divide(R_sum, len(EQ_SAMPLES))
    expected_T = jnp.true_divide(T_sum, len(EQ_SAMPLES))
    assert_array_equal(np.asarray(actual[0]), np.asarray(expected_R))
    assert_array_equal(np.asarray(actual[1]), np.asarray(expected_T))


# ---------------------------------------------------------------------------
# Error parity with the legacy tmm() checks
# ---------------------------------------------------------------------------

# Good inputs for the error cases; each case replaces one of them.
_GOOD_INPUTS = dict(
    material_list=STACK_MATERIALS,
    thickness_list=STACK_THICKNESS,
    thickness_deviation_list=DEVIATIONS,
    wavelength_arr=WAVELENGTHS,
    angle_of_incidences=ANGLES,
    polarization="s",
    sensitivity_analysis_sample_num=2,
    seed=SEED,
)

# (replacement, exception type, exact message). The messages are copied
# verbatim from the baseline source (git show 72617e8:tmmax/tmm.py, the
# L661-700 input checks), not from the shared helper.
_ERROR_CASES = [
    pytest.param(
        {"material_list": "Air"},
        TypeError,
        "material_list must be a list of material names",
        id="material-not-a-list",
    ),
    pytest.param(
        {"material_list": []},
        ValueError,
        "material_list cannot be empty",
        id="material-empty",
    ),
    pytest.param(
        {"material_list": ["Air", 5, "SiO2", "Air"]},
        TypeError,
        "all elements of material_list must be strings",
        id="material-non-string",
    ),
    pytest.param(
        {"thickness_list": jnp.asarray([100e-9, -150e-9, 120e-9])},
        ValueError,
        "all thickness values must be positive and nonzero",
        id="thickness-negative",
    ),
    pytest.param(
        {"thickness_list": jnp.asarray([100e-9])},
        ValueError,
        "thickness_list length must match material_list length minus two",
        id="thickness-length",
    ),
    pytest.param(
        {"wavelength_arr": jnp.asarray([-550e-9, 650e-9])},
        ValueError,
        "wavelength values must be positive",
        id="wavelength-nonpositive",
    ),
    pytest.param(
        {"wavelength_arr": 550e-9},
        TypeError,
        "wavelength_arr must be a jax array",
        id="wavelength-scalar",
    ),
    pytest.param(
        {"angle_of_incidences": jnp.asarray([0.0, 2.0])},
        ValueError,
        "angles of incidence must be between 0 degree and 90 degree",
        id="angle-out-of-range",
    ),
    pytest.param(
        {"angle_of_incidences": 0.0},
        TypeError,
        "angle_of_incidences must be a jax array",
        id="angle-scalar",
    ),
    pytest.param(
        {"polarization": "q"},
        ValueError,
        "polarization must be s or p",
        id="polarization",
    ),
]


@pytest.mark.parametrize(("bad", "expected_type", "message"), _ERROR_CASES)
def test_error_parity(bad, expected_type, message):
    """thickness_sensitivity raises the baseline tmm() input errors: the same
    exception types and the exact baseline message texts."""
    with pytest.raises(expected_type) as excinfo:
        thickness_sensitivity(**{**_GOOD_INPUTS, **bad})
    assert str(excinfo.value) == message


def test_validation_runs_after_sampling():
    """The input checks run after the sampler: a Python-list
    ``thickness_deviation_list`` (the sampler computes ``list / 100``) raises
    the sampler's TypeError even when the polarization is also invalid. Moving
    validation before sampling would flip which error is raised first."""
    with pytest.raises(TypeError):
        thickness_sensitivity(
            **{
                **_GOOD_INPUTS,
                "thickness_deviation_list": [2.0, 3.0, 4.0],
                "polarization": "q",
            }
        )


# ---------------------------------------------------------------------------
# Docstring guard
# ---------------------------------------------------------------------------


def test_docstrings_state_units_sampler_and_divisor():
    """Both docstrings tell the truth about units, the percent maximum, the
    (N - 1)/N factor, the nominal row, the PRNG flags and MFG-03."""
    doc = inspect.getdoc(thickness_sensitivity)
    for words in (
        "metres",
        "radians",
        "percent",
        "bimodal",
        "(N - 1) / N",
        "row 0 is the nominal",
        "1 = incoherent",
        "(n_angles, n_wavelengths)",
        "jax_threefry_partitionable",
        "x32 or x64",
        "MFG-03",
    ):
        assert words in doc, words
    sampler_doc = inspect.getdoc(generate_random_deviated_thicknesses)
    for words in ("metres", "percent", "bimodal", "row 0 is then forced to 1", "NOT a standard deviation", "jax_threefry_partitionable", "MFG-03"):
        assert words in sampler_doc, words
