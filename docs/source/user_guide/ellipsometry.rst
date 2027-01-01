Ellipsometry
============

An ellipsometer measures how a film changes the ratio of the two polarizations:

.. math:: \rho = \frac{r_p}{r_s} = \tan\Psi \; e^{-i\Delta}

in the tmmax convention (time factor :math:`e^{-i\omega t}`, ``N = n + ik``). Delta runs from 0 to 360 degrees.

.. code-block:: python

   import numpy as np
   from tmmax import ellipsometry as el, make_stack

   stack = make_stack(["Air", 1.457, 3.882 + 0.019j], [50e-9])
   out = el.evaluate(stack, [633e-9], [np.deg2rad(70)])
   el.to_degrees(out.psi), el.to_degrees(out.delta)        # 22.85, 95.86 degrees

**Fit N, C, S, not Delta.** ``N = cos 2Psi``, ``C = sin 2Psi cos Delta`` and ``S = sin 2Psi sin Delta`` are smooth. Delta jumps from 360 to 0,
and its derivative does not exist where ``Psi = 0``.

Other codes
-----------

- Byrnes ``tmm.ellips`` returns :math:`\Delta_B = \pi - \Delta`; use ``delta_from_byrnes`` and ``delta_to_byrnes``.
- pyElli uses the same :math:`\rho` as tmmax. The test-suite compares both codes.
- Mueller matrices are in the basis (p, s). Vendors disagree about the sign of the elements 34 and 43; ``s34_sign`` changes it.

Real samples and instruments
----------------------------

- **Backside light.** Mark the substrate ``incoherent=True`` and call ``evaluate_incoherent``. It returns N, C, S and the degree of
  polarization ``P``. ``backside_fraction`` is 1 for a polished and 0 for a roughened back side.
- **Non-uniform thickness, bandwidth, angular spread.** ``with_thickness_nonuniformity``, ``with_bandwidth`` and ``with_angle_spread`` wrap a
  forward model and average **intensities**; never average Psi or Delta. Their widths are traced, so they can be fitted.
- **Rotating analyser.** It cannot see the sign of Delta: ``reported_psi_delta(..., instrument="rae")`` gives what such an instrument prints.

``pseudo_dielectric`` reads a measurement as if the sample were a bare substrate. It is a quick look, not a fit.

Examples
--------

- :doc:`../examples/ellipsometry_01_oxide_on_si`
- :doc:`../examples/ellipsometry_02_cauchy_film_fit`
- :doc:`../examples/ellipsometry_03_total_reflection_and_plasmons`
