Which API?
==========

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * -
     - ``make_stack`` + ``spectrum``
     - ``tmm()`` of version 1.0
   * - Use it for
     - all new code
     - code that runs already
   * - Materials
     - names, numbers and objects
     - names
   * - Result
     - ``R, T, A``, amplitudes ``r, t``
     - ``(R, T)``
   * - ``jit``, ``vmap``, ``grad``
     - on the whole call
     - only on the inner functions
   * - Method
     - stable for any thickness
     - transfer matrices; ``method="stable"`` uses the new core
   * - Fields, colour, fits, design
     - yes, every module takes a ``Stack``
     - no
   * - Stability
     - stable since 2.0
     - frozen: same numbers in all releases

The same calculation in both:

.. code-block:: python

   import jax.numpy as jnp
   import numpy as np
   import tmmax
   from tmmax.tmm import tmm

   wl, angles = jnp.linspace(500e-9, 700e-9, 11), jnp.array([0.0, 0.6])
   R, T = tmm(["Air", "Y2O3", "TiO2", "SiO2"], jnp.array([63e-9, 20e-9]), wl, angles, polarization="p")
   new = tmmax.spectrum(tmmax.make_stack(["Air", "Y2O3", "TiO2", "SiO2"], [63e-9, 20e-9]), wl, angles, polarization="p")
   assert np.allclose(R, new.R, atol=1e-5) and np.allclose(T, new.T, atol=1e-5)

===============================================  ============================================================================
Version 1.0                                      New API
===============================================  ============================================================================
``material_list``, ``thickness_list``            ``make_stack(layers, thickness)``
``coherency_list=[0, 1]``                        ``incoherent=[False, True]``
``polarization='s'``                             the same, and ``"u"`` and ``"both"``
``out_of_range="nan"``                           ``from_arrays(..., extrapolation="nan")``, ``tmmax.validate.check_inputs``
``thickness_sensitivity(...)``                   ``jax.jacobian``, ``tmmax.manufacturing``
``tmmax.plots``                                  ``tmmax.plot``
===============================================  ============================================================================

The complete list of old functions and their successors is in :doc:`../dev/legacy_map`.
