From Byrnes tmm
===============

Change one line
---------------

.. code-block:: python

   import numpy as np
   import tmmax.compat.tmm as tmm                      # instead of: import tmm

   data = tmm.coh_tmm("s", [1.0, 2.2, 1.45, 1.52], [np.inf, 60, 95, np.inf], 0.3, 550)      # nm, as before
   data["R"], data["r"], tmm.absorp_in_each_layer(data)

The default precision is float32. Call ``jax.config.update("jax_enable_x64", True)`` at the top of the script to get the digits of the original.

Move to arrays
--------------

The usual double loop

.. code-block:: python

   wavelengths, angles = np.linspace(450, 650, 5), np.deg2rad([0, 30])
   R = [[tmm.coh_tmm("s", [1.0, 2.2, 1.45, 1.52], [np.inf, 60, 95, np.inf], th, wl)["R"] for wl in wavelengths] for th in angles]

becomes one call:

.. code-block:: python

   import tmmax

   stack = tmmax.make_stack([1.0, 2.2, 1.45, 1.52], [60e-9, 95e-9])
   s = tmmax.spectrum(stack, wavelengths * 1e-9, angles)
   assert np.allclose(R, s.R, atol=1e-5)                                                      # (n_angles, n_wavelengths)

Dispersive materials are part of the stack (``"TiO2"``, ``from_arrays(...)``), so there is no ``n_fn(lam)`` inside the loop.

Function by function
--------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Byrnes ``tmm``
     - tmmax
   * - ``coh_tmm(pol, n, d, th, lam)["R"]``
     - ``spectrum(make_stack(n, d[1:-1]), [lam], [th], polarization=pol).R[0, 0]``
   * - ``["r"]``, ``["t"]``, ``["T"]``
     - ``.r``, ``.t``, ``.T``
   * - ``["power_entering"]``
     - ``tmmax.fields.layer_absorption(...).power_entering``
   * - ``unpolarized_RT``
     - ``polarization="u"``
   * - ``coh_tmm_reverse``
     - ``tmmax.stack.reverse_stack(stack)``
   * - ``inc_tmm(..., c_list)``
     - ``make_stack(..., incoherent=[...])``, ``True`` where ``c_list`` has ``"i"``
   * - ``absorp_in_each_layer``, ``inc_absorp_in_each_layer``
     - ``tmmax.fields.layer_absorption(...).A``
   * - ``position_resolved``
     - ``tmmax.fields.field_profile`` or ``resample_profile``
   * - ``absorp_analytic_fn``
     - ``tmmax.fields.absorption_coefficients``
   * - ``ellips``
     - ``tmmax.ellipsometry.evaluate`` (:math:`\Delta = \pi - \Delta_\mathrm{Byrnes}`)
   * - ``tmm.color``
     - ``tmmax.color.color_report``

Differences to know
-------------------

- There is no limit for opaque layers; ``vw_list`` stays finite.
- The new API refuses a complex angle. Give ``xi = n0 sin(theta)`` for an absorbing first medium.
- ``T`` and ``A`` have the same definition in both codes.
