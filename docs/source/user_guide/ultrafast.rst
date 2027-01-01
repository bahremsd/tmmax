Phase and dispersion of coatings
================================

``tmmax.ultrafast`` gives the group delay (GD), its derivative (GDD) and higher orders of ``r`` and ``t``. The derivatives are exact: no phase
unwrapping and no finite differences.

.. code-block:: python

   import jax
   jax.config.update("jax_enable_x64", True)

   import numpy as np
   from tmmax import make_stack, ultrafast as uf
   from tmmax.materials import presets

   silica = presets.fused_silica_malitson1965()
   mirror = make_stack(["Air", *[2.3, silica] * 20, 1.52], [87e-9, 138e-9] * 20)
   d = uf.dispersion(mirror, np.linspace(740e-9, 860e-9, 121), angles=[0.0], orders=(1, 2, 3))
   d.gd, d.gdd, d.tod          # fs, fs^2, fs^3

Conventions
-----------

- Time factor ``exp(-i w t)``. ``GD = + d phi / d w``, so a positive GD is a delay. Some design programs use the opposite sign.
- Angular frequency in rad/fs. The external angle stays fixed while the frequency changes.
- ``r`` is referenced at the first interface; ``t`` runs from the first to the last interface.

Materials must be smooth
------------------------

A table with linear interpolation is a chain of straight lines: its curvature is zero, and so is the material part of the GDD. ``dispersion``
warns about it. Use a model (``Sellmeier``, ``Cauchy``) or ``make_tabulated(..., interp="cubic")``. Tables joined from two sources have kinks;
``dispersion`` names them.

Precision
---------

Use float64 when the optical thickness is above about 50 micrometres, ``|GDD|`` above about 1000 fs\ :sup:`2`, or the order 3 or higher.

A whole beam path
-----------------

.. code-block:: python

   glass = uf.plate_phase(silica, 2e-3, d.omega)        # 2 mm of glass
   total = uf.combine(glass, uf.bounces(d, 4))          # and four reflections

``coated_plate_transmission`` adds the two coatings of a plate. Echoes between the surfaces are not included; they come later than the pulse.

Designing for a GDD target
--------------------------

``dispersive_mirror_term``, ``gdd_term`` and ``gd_term`` are merit terms for ``tmmax.optim``. A constant group delay does not change a pulse, so
``gd_error`` removes the best offset. ``gdd_tolerance`` tells how much the GDD moves with thickness errors.

Beam shift
----------

``lateral_shift`` returns the Goos-Haenchen shift of a reflected beam, from the derivative of the phase with respect to the in-plane wavevector.

Check your setup against a closed form: ``gti_gdd``, ``qw_center_delay`` and ``sellmeier_gvd`` are in the package.

Examples
--------

- :doc:`../examples/ultrafast_chirped_mirror_gdd`
- :doc:`../examples/ultrafast_dispersion_budget`
- :doc:`../examples/ultrafast_gdd_design`
