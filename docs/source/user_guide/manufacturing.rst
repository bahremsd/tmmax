Production errors and yield
===========================

A coating never comes out as designed. ``tmmax.manufacturing`` draws realistic thickness and index errors and tells what they do.

.. code-block:: python

   import jax, numpy as np
   from tmmax import make_stack, manufacturing as mf

   stack = make_stack(["Air", *["TiO2", "SiO2"] * 8, 1.52], [58e-9, 94e-9] * 8)
   errors = mf.quartz_crystal_errors(tooling_sigma_rel=0.01, noise_sigma_m=2e-10)
   wl = np.linspace(450e-9, 650e-9, 201)
   out = mf.monte_carlo_spectrum(stack, wl, None, errors, jax.random.key(0), n_samples=1000)
   out.mean.R, out.std.R, out.quantiles.R

Which error model
-----------------

================================  =====================================================================
Model                             Meaning
================================  =====================================================================
``RelativeNormal(0.01)``          every layer has its own 1 % error
``AbsoluteNormal(2e-10)``         every layer has its own 0.2 nm error
``MaterialScale(0.01)``           one error per material and run (tooling factor)
``RateDrift(0.01, rho=0.9)``      errors of layers deposited one after the other are alike
``Compose((a, b))``               several sources together
================================  =====================================================================

Relative errors are fractions and absolute errors are metres. ``deposition_order`` matters only for a drift; the default says that the layer next to
the substrate comes first.

The same key gives the same random draws for two designs, so their difference has little noise.

Fast estimates
--------------

``thickness_jacobian`` with ``linear_error_std`` replaces Monte Carlo for small errors, and ``layer_sensitivity_ranking`` names the layers to control
best. At a maximum of R the first derivative is zero; ``second_order_mean_shift`` gives the average loss there. For errors of several per cent
or narrow filters use Monte Carlo.

Yield
-----

.. code-block:: python

   window = mf.SpecWindow(530e-9, 570e-9, lower=0.95, quantity="R")
   inner = mf.SpectrumObservable(stack, wl)
   mf.yield_estimate(inner, stack.thickness, errors, jax.random.key(1), (window,), wl, n_samples=2000,
                     material_ids=stack.layout[1:-1])

``smooth_yield`` has a gradient and can be maximised.

Index errors
------------

``prepare_index_stack`` gives every material (or, with ``split="all"``, every layer) an index error of its own; ``JointErrors`` and
``IndexObservable`` run thickness and index errors together. ``tmmax.thickness_sensitivity`` from version 1.0 is unchanged; new code should use this
module.

Uneven parts
------------

A chamber does not coat a part evenly. Describe the source and the holder, and every pixel gets its own thicknesses:

.. code-block:: python

   import jax
   import tmmax
   from tmmax import manufacturing as mfg

   design = tmmax.make_stack([1.0, 2.3, 1.45, 2.3, 1.52], [60e-9, 95e-9, 60e-9])
   sources = [mfg.PointSource((0.2, 0.0, 0.0), exponent=n) for n in (1.0, 1.5)]
   holder = mfg.Planetary(main_radius=0.35, height=0.6, tilt=0.1, gear_ratio=2.37, n_rev=4)
   chamber = mfg.Uniformity(holder, (None, *sources, None))              # one source per material slot
   process = mfg.Process(mfg.IndependentErrors(mfg.RelativeNormal(0.01)), chamber)
   grid = mfg.part_grid(0.1, 16)
   part = mfg.simulate_deposition(design, process, jax.random.key(0), xy_grid=grid)
   part.thickness_maps.shape                                             # (3, 16, 16)
   response = mfg.fabricated_response(design, part, wl)                  # response.R: (16, 16, 1, n_wl)
   mfg.uniformity_metrics(part.thickness_maps[0] / part.reference_thickness[0]).pm_percent

Optical monitoring
------------------

``monitoring_chart`` gives the expected signal of a run. ``simulate_runs`` stops every layer by its own signal, so the errors of the layers are
correlated and partly cancel each other:

.. code-block:: python

   chamber_stack = mfg.with_ambient(design)                              # vacuum
   chart = mfg.monitoring_chart(chamber_stack, mfg.MonitorConfig(550e-9))
   plan = mfg.MonitorPlan(500e-9, strategy="level")
   mfg.check_plan(chamber_stack, plan)                                   # an empty list: every layer has a usable signal
   runs = mfg.simulate_runs(chamber_stack, plan, mfg.RunConditions(signal_noise=1e-3), jax.random.key(0), n_runs=50)
   runs.thickness.std(axis=0)

``mfg.MonitoredControl(plan, conditions)`` is a control for ``Process``. Broadband monitoring is in ``tmmax.experimental.manufacturing``.

Temperature and moisture
------------------------

``thermal_stack`` expands films that are held by their substrate and ``center_wavelength_shift`` gives the drift of a peak in m/K. ``PorousFilm`` takes
up water: ``vacuum_to_air(stack)`` returns the stack in the chamber and the stack in use.

Examples
--------

- :doc:`../examples/tolerance_laser_mirror`
- :doc:`../examples/tolerance_ar_coating`
