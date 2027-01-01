Mixtures, temperature, graded layers, roughness, sheets and gain
================================================================

Every model on this page is an ordinary material, an ordinary list of layers or a different interface function. All of them work with ``jit``, ``vmap``
and ``grad``.

Mixtures and porous films
-------------------------

.. code-block:: python

   import jax.numpy as jnp
   import numpy as np
   import tmmax
   from tmmax.materials import Constant, mixture, porous

   silica = Constant(1.46, 0.0)
   foam = porous(silica, 0.5)                                       # Bruggeman, half air
   cermet = mixture([silica, 0.2 + 3.4j], [0.8, 0.2], model="maxwell_garnett", host=0)

``bruggeman`` treats the phases alike. ``maxwell_garnett`` needs a host with small, separate inclusions. ``looyenga``, ``lorentz_lorentz`` and
``linear_eps`` are also available. These rules hold when the grains are much smaller than the wavelength.

Temperature
-----------

Temperature is a number inside the material. ``at_temperature`` changes it in a material, in a stack, or in any other pytree.

.. code-block:: python

   from tmmax.materials import ThermoOptic, at_temperature

   hot = at_temperature(tmmax.make_stack([1.0, ThermoOptic(base=silica, dn_dT=1e-5), 1.52], [100e-9]), 400.0)

``SchottThermal`` is the Schott dn/dT formula, ``TempSellmeier`` has temperature-dependent Sellmeier terms, ``temperature_series`` interpolates between
measured tables and ``PhaseChange`` switches smoothly between two phases (for example VO2). Values outside the measured temperatures are clamped.

Alloys use ``composition_series``, and ``at_composition(series, x)`` gives the material at a composition ``x``.

Graded layers
-------------

.. code-block:: python

   from tmmax import profiles

   n, d = profiles.discretize_index(profiles.linear_profile, 500e-9, 40, 1.45, 2.3)
   graded = profiles.graded_stack(n, d, exit=1.52)
   wl = np.linspace(400e-9, 800e-9, 101)
   tmmax.spectrum(graded, wl).R

The error of the slices falls as one over the square of their number. ``profiles.sublayers_for_tolerance`` finds the number for a wanted accuracy and
``profiles.discretization_error`` returns an improved value together with an error estimate.

Rough and mixed interfaces
--------------------------

Features much smaller than the wavelength: either add a mixed layer (``tmmax.interlayers.with_roughness``) or damp the Fresnel coefficients:

.. code-block:: python

   from tmmax import core

   stack = tmmax.make_stack([1.0, 2.3, 1.52], [100e-9])
   rough = core.RoughParams(jnp.array([2e-9, 1e-9]))                 # rms roughness of every interface in metres
   tmmax.spectrum(stack, wl, interface_fn=core.rough_coefficients, interface_params=rough)

The light that the damped coefficients lose is scattered light. It appears in ``A``. ``tmmax.roughness.check_roughness`` tells when the model leaves its
range.

Conducting sheets and graphene
------------------------------

.. code-block:: python

   from tmmax import sheets

   chip = tmmax.make_stack([1.0, 1.46, 4.1 + 0.03j], [90e-9])
   params = sheets.graphene_params(chip.n_layers, at=0, mu_c_eV=0.2)
   tmmax.spectrum(chip, wl, interface_fn=sheets.graphene_coefficients, interface_params=params)

A sheet has no thickness, so no thin fake layer is needed. ``sheets.sheet_params`` takes any sheet conductivity in siemens.

Gain
----

``tmmax.experimental.active.with_gain(material, g)`` adds a power gain in 1/m. The calculation is linear: it is right below the laser threshold and
meaningless above it. ``tmmax.diagnostics`` reports an incoherent layer whose round-trip gain reaches one. A gain medium as the exit half-space has
no unique answer, and the diagnostics flag it.

Is this result reliable?
------------------------

.. code-block:: python

   from tmmax.diagnostics import describe, diagnostics

   describe(diagnostics(stack, wl), wavelengths=wl)                  # an empty list: nothing suspicious

The report covers total reflection at the exit, tables used outside their range, opaque layers, half-spaces with gain or loss and the energy balance.

Kramers-Kronig consistency
--------------------------

``tmmax.materials.kk_check(material, wl_min_m=..., wl_max_m=...)`` compares ``eps1`` with the transform of ``eps2``. Data tables that were pieced
together from several sources often fail. ``cody_lorentz`` is a model for amorphous semiconductors with an Urbach tail and it is Kramers-Kronig
consistent by construction.

Examples
--------

- :doc:`../examples/graphene_optical_contrast`
- :doc:`../examples/roughness_scatter_loss`
- :doc:`../examples/graded_ar_coating`
- :doc:`../examples/gain_fabry_perot`
