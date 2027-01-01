Surface plasmon resonance
=========================

The stack goes from the prism to the sample. Angles are measured inside the prism, in radians.

.. code-block:: python

   import numpy as np
   import tmmax
   from tmmax import plasmonics as spr

   chip = tmmax.make_stack([1.515, 0.18344 + 3.4332j, 1.333], [50e-9])     # glass, gold, water at 633 nm
   sensor = spr.make_sensor(chip, wavelength=633e-9)
   x = spr.find_resonance(np.deg2rad(72.0), sensor)
   dip = spr.resonance_metrics(x, sensor, bracket=np.deg2rad([60.0, 89.0]))
   S = spr.resonance_sensitivity(x, sensor)                               # rad per RIU
   np.rad2deg(float(S)), spr.figure_of_merit(S, dip.fwhm)

``make_sensor(chip, angle=...)`` scans the wavelength instead. All results can be differentiated, for example with respect to the gold thickness.
``prism_internal_angle`` converts the angle on the goniometer to the angle in the prism. The width of the dip depends on the reference level ``R_ref``;
state it together with the width.

Examples
--------

- :doc:`../examples/surface_plasmon_sensor`
- :doc:`../examples/infrared_atr_germanium`
