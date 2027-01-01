Designing a coating
===================

Work in float64. A design has three parts: a start, targets, and an optimiser.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import numpy as np
   from tmmax import design as ds

   start = ds.quarter_half_quarter(550e-9, outer="MgF2", middle="ZrO2", inner="Al2O3", substrate=1.52).stack
   targets = ds.compile_targets([
       ds.spectral_target("R", np.linspace(420e-9, 680e-9, 53), 0.0, tol=0.005),
       ds.spectral_target("R", np.linspace(420e-9, 680e-9, 27), 0.01, tol=0.01, angle=np.deg2rad(30), kind="le"),
   ])
   out = ds.refine(start, targets, bounds=(5e-9, 300e-9))
   stack = ds.apply_result(start, out)
   print(ds.format_report(ds.design_report(stack, wavelength0=550e-9, tset=targets, sigma=1e-9)))

The merit is a root mean square in units of the tolerance: 1 means "one tolerance off", 0 means that every target is met.

Formulas
--------

.. code-block:: python

   notch = ds.formula_to_stack("[(5H 5L)^2 (3H 3L)^9 (5H 5L)^2] 2H 1L", symbols={"H": "Al2O3", "L": "SiO2"}, wavelength0=532e-9,
                               incident="Air", substrate=1.52, written_from="substrate")

``written_from`` is required. Papers write stacks from the air side or from the substrate side, and a wrong guess turns the design around.

Which optimiser
---------------

- ``refine`` finds the nearest minimum. ``"lbfgsb"`` is the default; ``"lm"`` is fast close to the solution.
- ``multistart`` tries many starts. Look at ``consistency_curve``: a flat beginning means that several runs found the same minimum.
- ``needle_optimize`` adds layers where they help. ``gradual_evolution`` starts from the bare substrate and keeps every stage; ``pareto_front`` shows the useful
  compromises between quality, number of layers and thickness.
- ``robust_refine`` minimises the expected merit after production errors. The nominal merit gets worse and the produced parts get better.

Phase targets such as ``"gdd_r"`` use the exact derivatives of ``tmmax.ultrafast``. ``custom_target`` takes any function of a spectrum.

Files
-----

``save_design`` writes ``.json`` (everything), ``.csv`` (a layer list) or ``.txt`` (a formula); ``load_design`` reads them. ``layer_table`` lists the layers in deposition
order, the layer next to the substrate first.

Analytic tools and graded coatings
----------------------------------

.. code-block:: python

   import numpy as np
   import tmmax
   from tmmax import design, profiles

   wl = np.linspace(400e-9, 800e-9, 201)
   period = tmmax.make_stack([1.0, 1.45, 2.3, 1.45, 1.0], [47e-9, 60e-9, 47e-9])
   design.equivalent_layer(period, wl).stopband                         # where the period reflects
   design.qw_edges(550e-9, 2.3, 1.45)                                    # edges of the stop band of a quarter-wave mirror
   design.herpin_triplet(1.8, 1.0, 550e-9, outer=1.45, inner=2.3)        # three layers that act as one with n = 1.8

   profile = lambda x: design.rugate_profile(x, n_avg=1.8, n_amp=0.1, wavelength0=532e-9, n_periods=30)
   n, d = design.discretize_profile(profile, 15 * 532e-9, 480)
   tmmax.spectrum(profiles.graded_stack(n, d, exit=1.52), wl).R

``design.fourier_synthesis`` proposes a graded profile for a wanted transmittance.
