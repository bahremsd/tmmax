Photovoltaics
=============

``tmmax.pv`` turns the absorption of every layer into currents. Currents are A/m\ :sup:`2` (``to_mA_per_cm2`` converts), lengths
are metres, and layers are counted from 0 **without** the incidence medium.

.. code-block:: python

   import numpy as np
   import tmmax
   from tmmax import fields, pv

   wl = np.linspace(300e-9, 800e-9, 251)
   cell = tmmax.make_stack(
       ["Air", "SiO2_Malitson1965", "ITO", "TiO2", 2.6 + 0.35j, 0.15 + 3.5j, "Air"],
       [1e-3, 110e-9, 30e-9, 300e-9, 100e-9],
       incoherent=[True, False, False, False, False],        # the glass is thick
   )
   A = fields.layer_absorption(cell, wl, polarization="u")    # sunlight is unpolarized
   j = pv.short_circuit_current(A, wl, active_layers=3)       # AM1.5G, IQE = 1
   losses = pv.current_loss_breakdown(A, wl, active_layers=3)
   pv.loss_rows(losses, ["glass", "ITO", "TiO2", "absorber", "back"])

Spectra and grids
-----------------

The solar spectrum has narrow absorption lines. ``photon_weights`` integrates the full ASTM G173 table exactly against a result that
is linear between your grid points, so a 2 nm grid is enough when it resolves the fringes of the stack
(``tmmax.validate.check_stack_grid``).

Depth profiles, EQE and IQE
---------------------------

- ``generation_rate(stack, wl)`` gives ``G(z)`` in m\ :sup:`-3` s\ :sup:`-1`, on points inside each layer or on your own mesh.
- ``eqe(coefficients, wl, active_layers=..., collection=...)`` weights the absorption profile with a collection probability:
  ``ConstantCollection``, ``StepCollection``, ``ExponentialCollection``, ``ExcitonDiffusionCollection`` or ``TabulatedCollection``.
  Diffusion lengths are data, so they can be fitted.
- ``iqe_from_measured_eqe`` divides a measured EQE by the absorptance of the active layers. ``apparent_iqe = EQE / (1 - R)`` is
  too small whenever electrodes absorb; plot both.

These profiles are optical. They are not a device simulation.

Tandem cells
------------

``subcell_currents(A, wl, subcells=((3,), (6, 7)))`` gives one current per subcell, ``two_terminal_current`` the smallest one and
``current_mismatch`` their relative spread. ``include_exit=True`` counts the light that enters a thick wafer below the stack.

Optimising a cell
-----------------

``jsc_term`` and ``tandem_term`` return ``fn(params, data)`` objectives of the free thicknesses. Maximise them, for example with
``tmmax.optim``:

.. code-block:: python

   from tmmax.optim import Param, make_space, scipy_minimize
   term = pv.jsc_term(cell, wl, active_layers=3, free_layers=(1, 2, 3))
   d0 = cell.thickness[1:4]
   space = make_space(d0, Param(lower=10e-9, upper=600e-9))
   best = scipy_minimize(lambda d, data: -term.fn(d, data), d0, term.data, space=space)

Limits and detectors
--------------------

``max_photocurrent(bandgap_ev=1.6)`` is the photon limit, ``lambertian_absorptance`` the light-trapping limit of a thick slab, and
``responsivity``, ``spectral_peak`` and ``selectivity`` describe photodetectors.

Export
------

``tmmax.io.generation`` writes ``G(z)`` and layer absorption for device simulators, and ``lookup_table`` with
``write_lookup_table`` gives ray tracers R, T and A from both sides of the stack.

Examples
--------

- :doc:`../examples/pv_perovskite_on_glass`
- :doc:`../examples/pv_perovskite_silicon_tandem`
