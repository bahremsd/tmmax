Thermal emission and radiative cooling
======================================

A surface emits in every direction and polarization as well as it absorbs. So the emissivity is ``1 - R - T``.

.. code-block:: python

   import numpy as np
   import tmmax
   from tmmax import spectra, thermal

   stack = tmmax.make_stack([1.0, 1.45 + 0.1j, 3.4 + 0.01j, 0.5 + 20j], [1e-6, 2e-6])       # constant indices keep the example short
   wl = np.geomspace(4e-6, 60e-6, 500)
   thermal.check_planck_coverage(wl, 300, min_fraction=0.9)          # raises if the grid misses the radiation
   eps = thermal.hemispherical_emissivity(stack, wl)
   thermal.band_emissivity(eps, wl, 300.0)

The material data must reach far into the infrared. At 300 K almost half of the radiation lies beyond 14 micrometres. A table that ends earlier gives
a wrong number without any error, so ``check_planck_coverage`` raises instead of extrapolating.

Radiative cooling needs one grid for the sun and the infrared:

.. code-block:: python

   wl = np.concatenate([np.arange(300, 4000, 10) * 1e-9, np.geomspace(4.01e-6, 60e-6, 600)])
   sky = spectra.box_atmosphere(wl, (8e-6, 13e-6), t_in=0.9)          # or tmmax.io.load_atmosphere("sky.txt")
   setup = thermal.cooling_setup(wl, t_atm=sky)
   thermal.cooling_power_of_stack(stack, setup, T=300.0, T_amb=300.0, h_c=6.0)

The packaged sky is a box model for teaching. Use a calculated or measured transmittance for real work. Mark a thick substrate as incoherent.

Solar absorbers, emitters for thermophotovoltaics and low-e glass
-----------------------------------------------------------------

.. code-block:: python

   weights = spectra.make_spectral_weights(wl, spectra.am15g())
   A = 1 - tmmax.spectrum(stack, wl, polarization="u").R[0]
   eps = thermal.hemispherical_emissivity(stack, wl)
   alpha = thermal.solar_absorptance(A, weights)
   thermal.photothermal_efficiency(alpha, 0.1, T=700.0, concentration=50.0)
   thermal.tpv_metrics(eps, wl, T=1500.0, bandgap_wavelength=1.7e-6).spectral_efficiency
   thermal.lowe_normal_emissivity(1 - A, wl)

Examples
--------

- :doc:`../examples/radiative_cooler`
