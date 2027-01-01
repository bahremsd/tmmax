Fields and absorption inside a stack
====================================

.. code-block:: python

   import numpy as np
   from tmmax import fields, make_stack

   stack = make_stack([1.0, 2.0 + 0.01j, 3.9 + 0.02j, 0.1 + 5j], [80e-9, 300e-9])
   wl, angles = np.linspace(500e-9, 700e-9, 41), np.array([0.0, 0.5])
   A = fields.layer_absorption(stack, wl, angles, polarization="u")      # A.A: (n_angles, n_wl, N), R + T + sum A = 1
   p = fields.field_profile(stack, wl, angles, polarization="p", points_per_layer=100)

- ``layer_absorption`` works for any pattern of coherent and incoherent layers. It uses the exact depth integral of each layer,
  so weak absorption keeps its precision in float32.
- ``field_profile`` returns ``|E|^2`` relative to the incident field, and ``S_z``, ``S_x`` and the absorbed power per depth ``a(z)`` in 1/m
  relative to the incident power. Both faces of a layer are sampled, because ``a(z)`` and (for p) ``|E|^2`` jump at an interface.
  ``outputs=("E",)`` adds the complex components.
- ``resample_profile`` gives the same quantities on any depth grid.
- ``absorption_coefficients`` describes ``a(z)`` with five numbers per layer; ``integrate_absorption`` integrates it between two
  depths without sampling.
- In an incoherent layer the fields are fringe averages, and complex fields do not exist.

Laser coatings
--------------

``interface_field_intensity`` gives ``|E|^2`` on both sides of every interface, ``layer_peak_intensity`` the exact maximum in each layer, and
``lidt_term`` a smooth objective that lowers the peak in the layers you mark. ``|E|^2`` is the relevant number for femtosecond pulses.
Real damage also depends on defects, pulse length and material; tmmax does not predict thresholds.

How the numbers are checked
---------------------------

The tests compare fields, ``S_z``, ``a(z)`` and ``A_j`` with Byrnes ``tmm`` (``position_resolved``, ``absorp_in_each_layer``,
``inc_absorp_in_each_layer``) to 1e-12 in float64, check ``S_z`` continuity and ``-dS_z/dz = a``, derive ``S_x`` from Maxwell's equations by
finite differences, and compare incoherent layers with the phase average of a coherent stack.

Examples
--------

- :doc:`../examples/laser_mirror_standing_wave`
