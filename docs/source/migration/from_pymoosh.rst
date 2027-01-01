From PyMoosh
============

PyMoosh describes a structure with a list of **permittivities**, a list of indices into it, and thicknesses in **nanometres** that include both outer media.
Checked with PyMoosh 4.0.1.

.. skip: needs PyMoosh

.. code-block:: python

   import PyMoosh as pm

   structure = pm.Structure([1.0, 2.3**2, 1.45**2, 1.52**2], [0, 1, 2, 3], [0, 60, 90, 0])
   r, t, R, T = pm.coefficient(structure, 550.0, 0.5, 0)          # wavelength in nm, angle in radians, 0 = s, 1 = p

.. code-block:: python

   import numpy as np
   import tmmax

   stack = tmmax.make_stack([1.0, 2.3, 1.45, 1.52], [60e-9, 90e-9])
   s = tmmax.spectrum(stack, [550e-9], [0.5])
   assert abs(s.r[0, 0] - (-0.63116308 + 0.01507505j)) < 1e-5     # the value of PyMoosh

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - PyMoosh
     - tmmax
   * - permittivity ``eps``
     - index ``n = sqrt(eps)``
   * - polarization ``0``, ``1``
     - ``"s"``, ``"p"``
   * - ``coefficient``: ``r, t, R, T``
     - ``spectrum(...)``: the same ``r, R, T``; ``t`` of p light differs by the factor ``n_last / n_first``
   * - ``spectrum``, ``angular``
     - arrays of wavelengths or angles in one call
   * - ``absorption``
     - ``tmmax.fields.layer_absorption``
   * - ``field``, ``fields``
     - ``tmmax.fields.field_profile`` (plane waves only, no beams)
   * - ``differential_evolution``, ``QODE``, ``bfgs``
     - ``tmmax.design.refine``, ``multistart``, ``needle_optimize``
   * - ``Beam``, ``Window``, 2D fields of a beam
     - not in tmmax
