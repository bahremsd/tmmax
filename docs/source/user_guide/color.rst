Colour of coatings
==================

.. code-block:: python

   import numpy as np
   from tmmax import color, make_stack

   stack = make_stack(["Air", 1.46, 3.9 + 0.02j], [300e-9])          # oxide on silicon
   out = color.color_report(stack, rgb_space="sRGB")
   out.Lab, out.rgb, out.in_gamut

``color_report`` is the one-call form. In a loop, build the weights once and use the pure function:

.. code-block:: python

   weights = color.color_setup(illuminant="D65", observer="CIE1931_2")
   chart = color.color_vs_thickness(stack, weights, 0, np.linspace(0, 1e-6, 201), rgb_space="sRGB")
   report = color.angle_color_stability(stack, weights, np.deg2rad([0, 20, 40, 60]))

Units: XYZ and Lab on the 0 to 100 scale, hue in degrees, all other angles in radians.

What to watch
-------------

- **Range.** The eye sees 380 to 780 nm. If a material table ends inside that range, the nearest value is used and ``color_report`` warns.
- **Step.** 5 nm is enough for thin films. Films above about 1 micrometre have narrow fringes: pass ``step=1e-9`` to ``color_setup``.
- **Screen colours.** Many interference colours are outside sRGB. ``in_gamut`` tells you, and ``display_error`` gives the difference in CIEDE2000.
- **Differences.** Use ``delta_E2000`` for reports and ``delta_E2000_squared`` as a loss.

Tolerances
----------

.. code-block:: python

   import jax
   from tmmax import manufacturing as mf

   obs = color.ColorObservable(stack, weights)
   linear = color.color_sensitivity_linear(obs, sigma=0.01 * stack.thickness)
   mc = color.color_monte_carlo(obs, mf.RelativeNormal(0.01), jax.random.key(0), tolerance=2.0)

Glass and windows
-----------------

``photometric_weights``, ``solar_weights``, ``uv_weights`` and ``damage_weights`` give the averages used for glazing. ``tmmax.experimental.glazing`` builds a
report in the style of EN 410 and ISO 9050; it is not certified. ``tmmax.experimental.color`` has dominant wavelength, colour temperature,
whiteness, the colour rendering index and CIECAM16.

The CIE tables come from the ``colour-science`` package (BSD-3-Clause); ``color.data`` names the origin of every file.

Examples
--------

- :doc:`../examples/colour_01_ar_coating_vs_angle`
- :doc:`../examples/colour_02_oxide_on_silicon_chart`
- :doc:`../examples/colour_03_sensitivity_ellipsoid`
- :doc:`../examples/colour_04_hit_a_target_colour`
