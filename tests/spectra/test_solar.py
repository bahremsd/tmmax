"""Packaged solar spectra and pure helpers (SPEC-01)."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tmmax import spectra, units
from tmmax.io import load_spectrum
from tmmax.spectra.loaders import load_table


def test_totals(precision):
    for spectrum, total in ((spectra.am15g(), 1000.37), (spectra.am15d(), 900.14), (spectra.g173_extraterrestrial(), 1347.9)):
        assert np.trapezoid(spectrum.irradiance, spectrum.wavelength) == pytest.approx(total, abs=0.05)
        assert float(spectra.total_irradiance(spectrum)) == pytest.approx(total, abs=0.06)


@pytest.mark.parametrize("gap, mA", [(1.12, 43.81), (1.55, 27.20), (1.60, 25.40), (1.68, 23.06)])
def test_maximum_photocurrent(x64, gap, mA):
    wl, flux = spectra.photon_flux_table(spectra.am15g())
    keep = wl <= units.eV_to_m(gap)
    current = units.Q_ELECTRON * np.trapezoid(flux[keep], wl[keep]) * 0.1
    assert current == pytest.approx(mA, abs=0.05)


def test_flux_is_zero_outside_and_transforms(precision):
    wl = jnp.asarray([200e-9, 500e-9, 5e-6], precision.real)
    flux = spectra.photon_flux(spectra.am15g(), wl)
    assert flux[0] == 0 and flux[2] == 0 and flux[1] > 0 and flux.dtype == precision.real
    assert np.isfinite(jax.grad(lambda w: spectra.photon_flux(spectra.am15g(), w))(wl[1]))
    scaled = spectra.scale_spectrum(spectra.am15g(), 500.0)
    assert float(spectra.total_irradiance(scaled)) == pytest.approx(500, rel=1e-5)


def test_units_and_files(tmp_path):
    nm = spectra.spectrum_from_arrays([400, 500], [1.0, 2.0], wavelength_unit="nm", irradiance_unit="W/m2/nm")
    um = spectra.spectrum_from_arrays([0.4, 0.5], [1e3, 2e3], wavelength_unit="um", irradiance_unit="W/m2/um")
    np.testing.assert_allclose(nm.wavelength, um.wavelength)
    np.testing.assert_allclose(nm.irradiance, um.irradiance)
    path = tmp_path / "lamp.csv"
    path.write_text("nm,W\n400,1\n500,2\n")
    np.testing.assert_allclose(load_spectrum(path).irradiance, nm.irradiance)
    for x, y, text in (([500, 400], [1, 1], "increasing"), ([1, 2], [1, -1], ">= 0"), ([1, 2], [1, np.nan], "finite")):
        with pytest.raises(ValueError, match=text):
            spectra.spectrum_from_arrays(x, y)


def test_lazy_and_cached():
    code = "import tmmax, sys; assert 'tmmax.spectra' not in sys.modules and 'numpy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    assert load_table("astm_g173_03") is load_table("astm_g173_03")
    with pytest.raises(ValueError):
        load_table("astm_g173_03")[0, 0] = 1
