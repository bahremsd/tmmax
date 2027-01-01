Comparing with a real measurement
=================================

A calculated spectrum is for one plane wave at one wavelength. An instrument uses a cone of angles, a finite slit and some
polarization, and it adds **powers**. ``tmmax.measurement`` builds the matching weighted sums.

.. code-block:: python

   import numpy as np
   from tmmax import make_stack, measurement as ms

   stack = make_stack(["Air", "TiO2", "SiO2", 1.52], [60e-9, 94e-9])
   wl = np.linspace(500e-9, 600e-9, 51)

   cone = ms.cone_quadrature(ms.half_angle_from_fnumber(4.0), tilt=np.deg2rad(15))   # f/4 beam at 15 deg
   T = ms.cone_average(stack, wl, cone, quantity="T")

   setup = ms.Measurement(cone=cone, bandwidth=ms.slit_quadrature(2e-9))             # plus a 2 nm triangular slit
   T = ms.measure(ms.stack_forward, stack, wl, setup)

- **Cone.** ``weighting="projected"`` (default) is a uniformly filled pupil. Cone angles are in the incidence medium, or in air with
  ``cone_in="air"``. ``collection_half_angle`` models a detector that misses part of the beam; that power stays lost.
- **f-number.** ``convention="paraxial"`` is ``arctan(1/2N)`` and ``"na"`` is ``arcsin(1/2N)``. Check which one your lens data use.
- **Slit.** Triangle, rectangle or Gaussian by full width at half maximum, in wavelength or wavenumber.
- **Polarization.** ``PolarizationState(degree, azimuth, sensitivity)`` for a collimated beam; a cone carries its own weights.
- **Thick substrate.** Mark the layer ``incoherent=True``. ``substrate_orders`` keeps a finite number of round trips.
- **Partial coherence.** ``phase_averaged_spectrum`` averages over the round-trip phase of a layer; ``spread_from_bandwidth`` and
  ``spread_from_roughness`` give the spread.

Presets: ``collimated``, ``spectrophotometer``, ``sphere_d8``, ``microscope``, ``camera_cone`` and ``hemispherical``. Their numbers are
arguments, not facts about your instrument. ``measurement_cost`` tells how many solver points a setup needs.

Examples
--------

- :doc:`../examples/filter_converging_beam`
- :doc:`../examples/spectrophotometer_measurement`
