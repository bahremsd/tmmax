Fitting measured spectra
========================

``tmmax.fit`` finds the thickness, the dispersion parameters or n and k that reproduce a measurement. Work in float64:

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import jax.numpy as jnp
   import numpy as np
   import tmmax
   from tmmax import fit, io, make_stack
   from tmmax.materials import Cauchy
   from tmmax.optim import Param

   # a made-up measurement, so that the example runs: 420 nm film, 0.2 % noise
   wl = np.linspace(450e-9, 1000e-9, 120)
   film = make_stack(["Air", Cauchy(a=1.9, b_um2=0.02), "SiO2"], [420e-9])
   T = 100 * np.asarray(tmmax.spectrum(film, wl, polarization="u").T[0]) + np.random.default_rng(0).normal(0, 0.2, wl.size)
   np.savetxt("film.csv", np.c_[wl * 1e9, 0 * wl, T, 0 * wl + 0.2], delimiter=",", header="wavelength[nm],angle[deg],T[%],sigma_T[%]", comments="")

   data = io.read_csv("film.csv")                     # wavelength[nm],angle[deg],T[%],sigma_T[%]
   stack = make_stack(["Air", Cauchy(a=1.7, b_um2=0.01), "SiO2"], [300e-9])
   fit.list_parameters(stack)                         # every name you can free

   free = {
       "thickness[0]": Param(lower=50e-9, upper=2e-6, scale=1e-9),
       "materials[1].a": Param(lower=1.3, upper=2.5),
       "materials[1].b_um2": Param(lower=0.0, upper=0.1),
   }
   model = fit.make_model(stack, free, quantity="T", polarization="u", paired=True)
   result = fit.least_squares(model, data, scan={"thickness[0]": np.linspace(100e-9, 1e-6, 60)})
   print(fit.format_report(result))

**Scan the thickness first.** A film with several fringes gives a cost with many minima, one about every ``wavelength / (2 n)``.

**A thick substrate is incoherent.** Use ``film_on_substrate`` or ``incoherent=[False, True]``. A coherent 1 mm glass shows fringes that no
spectrophotometer resolves.

How sure am I?
--------------

``format_report`` prints standard errors, 90 % intervals, the strongest correlations and warnings. Read the correlations: for a thin film
the thickness and the index do nearly the same job, and a fit can converge to a wrong pair. ``diagnose`` lists the reasons for doubt.
``information_criteria_of`` helps to decide if one more parameter is worth it.

Which tool
----------

=======================================  ==========================================================
Data                                     Function
=======================================  ==========================================================
Transmission with fringes                ``swanepoel`` and ``cauchy_start`` for a start, then ``least_squares``
Psi and Delta                            ``quantity="NCS"`` with a ``psi_delta`` measurement
No dispersion model                      ``Knots`` with ``smoothness``, or ``pointwise_nk`` with at least 3 numbers per wavelength
Several samples or instruments           ``global_fit`` with shared names
Reflectance of a micrometre film         ``fft_thickness``, then ``refine_thickness``
Wafer map or growth run                  ``fit_batch`` or ``fit_sequence``
No data yet                              ``predicted_uncertainty`` and ``select_measurements``
=======================================  ==========================================================

Free numbers besides the stack: ``"aoi_offset"`` (radians), ``"scale"`` and ``"offset"`` of the instrument.

What was really deposited?
--------------------------

``reverse_engineer`` starts from the design and finds the thickness errors that explain the measured spectra. The error model of the machine is the prior.

.. code-block:: python

   design_stack = tmmax.make_stack([1.0, 2.35, 1.46, 2.35, 1.52], [60e-9, 95e-9, 60e-9])
   part = design_stack.with_thickness(design_stack.thickness * jnp.array([1.02, 0.99, 1.01]))
   wl = np.linspace(420e-9, 800e-9, 60)
   data = [fit.Measured(wl, np.asarray(tmmax.spectrum(part, wl).R[0]), 1e-3, "R", "s")]
   result = fit.reverse_engineer(design_stack, data, layer_sigma=0.02, scale_sigma=0.0)
   result.thickness, result.standard_error
   fit.identifiability_report(result)

The report names values that the prior decided and layers that change the data in the same way. ``tmmax.design.reoptimize_remaining`` then adapts the
layers that are not deposited yet.

Examples
--------

- :doc:`../examples/materials_model_fit`
- :doc:`../examples/ellipsometry_04_nk_from_transmission`
