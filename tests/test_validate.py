"""Edge validators, unit hints and checkify wrapper (API-06)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.validate import MaterialRangeWarning, check_incidence, check_inputs, checked, suggest, unit_hint

STACK = tmmax.make_stack([1.0, 2.0, 1.5], [100e-9])
WL = np.linspace(4e-7, 7e-7, 5)


@pytest.mark.parametrize(
    "args, kwargs, text",
    [
        ((np.array([550.0]),), {}, r"550 looks like nm; .*550e-9 or 550\*tmmax.units.nm"),
        ((np.array([0.55]),), {}, r"0.55 looks like µm; .*tmmax.units.um"),
        ((WL, [0.0, 45.0]), {}, "look like degrees"),
        ((WL, [-0.1]), {}, "must be in"),
        ((WL, [0.1]), {"xi": [0.1]}, "not both"),
        ((-WL,), {}, "> 0"),
        ((WL,), {"polarization": "S"}, "case-sensitive"),
        ((WL,), {"polarization": "x"}, "'both'"),
    ],
)
def test_messages(args, kwargs, text):
    with pytest.raises(ValueError, match=text):
        check_inputs(STACK, *args, **kwargs)


def test_good_inputs_pass():
    check_inputs(STACK, WL, [0.0, np.pi / 2], polarization="u")
    check_inputs(STACK, [1.0], unit_hints=False)
    assert unit_hint("wavelength", [0.55e-6], "wavelength") is None
    assert suggest("Sio2", ["SiO2", "SiO", "TiO2"]).startswith("Did you mean: 'SiO2'")
    assert suggest("zzz", ["SiO2"]) == ""
    names = ["Air", "Al2O3", "Au_JohnsonChristy1972", "Au_Olmon2012_evap", "NBK7_Schott", "NaF", "TiO2"]
    assert suggest("Au", names) == "Did you mean: 'Au_JohnsonChristy1972', 'Au_Olmon2012_evap'?"  # the data sets of the material
    assert suggest("BK7", names) == "Did you mean: 'NBK7_Schott'?"


def test_thickness_hint_at_the_edge():
    with pytest.raises(ValueError, match="thickness 100 looks like nm"):
        tmmax.make_stack([1.0, 2.0, 1.5], [100.0])
    tmmax.make_stack([1.0, 2.0, 1.5], [100.0], unit_hints=False)


def test_incidence_rules():
    check_incidence(1.5 + 0.01j, [0.0])
    check_incidence(1.5 + 0.01j, xi=[0.5])
    with pytest.raises(ValueError, match="give xi explicitly"):
        check_incidence(1.5 + 0.01j, [0.3])
    with pytest.raises(ValueError, match="gain"):
        check_incidence(1.5 - 0.01j, [0.0])


def test_tabulated_grid_mismatch_is_found():
    t = tmmax.tabulate(STACK, WL)
    check_inputs(t, WL)
    with pytest.raises(ValueError, match="another wavelength grid"):
        check_inputs(t, WL * 1.1)


def test_checked_under_jit_and_vmap():
    f = jax.jit(checked(lambda s, wl: tmmax.spectrum(s, wl).R))
    err, _ = f(STACK, WL)
    assert err.get() is None
    err, _ = f(STACK.with_thickness(jnp.array([-1e-7])), WL)
    assert "thickness must be >= 0" in err.get()
    batch = jax.vmap(lambda d: checked(lambda s, wl: tmmax.spectrum(s, wl).R)(STACK.with_thickness(d), WL)[0])
    assert batch(jnp.array([[1e-7], [2e-7]])).get() is None


def test_missing_data_warns(recwarn):
    far = np.linspace(5e-6, 15e-6, 5)
    check_inputs(tmmax.make_stack(["Air", "Si", "Air"], [100e-9]), far)  # the table of air ends at 10 um: no harm
    check_inputs(tmmax.make_stack([1.0, tmmax.materials.Cauchy(a=1.9), 1.5], [100e-9]), far)
    assert not recwarn.list
    with pytest.warns(MaterialRangeWarning, match="Si has no data at 400 to 700 nm; the nearest value is used"):
        check_inputs(tmmax.make_stack(["Air", "Si", 1.5], [100e-9]), WL)
