Quickstart
==========

Three steps: describe the stack, compute the spectrum, differentiate if you need to. Lengths are in metres, angles in radians.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import numpy as np
   import tmmax
   from tmmax.units import deg, nm

1. Describe the stack
---------------------

List the media from the side of the light to the exit side. The first and the last are half-spaces, so there are two more media than thicknesses. A medium is
a name from the database, a number ``n + ik``, or a material object.

.. code-block:: python

   stack = tmmax.make_stack(
       ["Air", "MgF2_Dodge1984_o", "TiO2", 1.52],
       thickness=[95 * nm, 12 * nm],
   )

``tmmax.io.list_materials()`` shows all names and ``tmmax.io.describe("TiO2")`` the source and the range of a table. :doc:`user_guide/materials` helps to
choose one.

2. Compute the spectrum
-----------------------

.. code-block:: python

   wavelengths = np.linspace(400 * nm, 800 * nm, 201)
   angles = np.array([0, 30, 60]) * deg

   s = tmmax.spectrum(stack, wavelengths, angles, polarization="u")     # "s", "p", "u" (average) or "both"
   s.R.shape                                                            # (3, 201): angles, wavelengths
   s.T, s.A                                                             # A = 1 - R - T

   both = tmmax.spectrum(stack, wavelengths, angles, polarization="both")
   both.p.R, both.s.r                                                   # powers and complex amplitudes

.. code-block:: python

   from tmmax import plot

   fig, ax = plot.plot_spectrum(wavelengths, s, quantities=("R",), angle_index=0)

3. Differentiate, vectorize, compile
------------------------------------

A stack is a JAX pytree and ``spectrum`` is a pure function. ``jax.grad``, ``jax.vmap`` and ``jax.jit`` work on everything in between.

.. code-block:: python

   ready = tmmax.tabulate(stack, wavelengths)           # materials on this grid, once

   @jax.jit
   def mean_reflectance(thickness):
       return tmmax.spectrum(ready.with_thickness(thickness), wavelengths).R.mean()

   d = stack.thickness
   print(mean_reflectance(d), jax.grad(mean_reflectance)(d))

   many = d * jnp.linspace(0.9, 1.1, 50)[:, None]       # 50 coatings at once
   print(jax.vmap(mean_reflectance)(many).shape)

Use that to design a coating:

.. code-block:: python

   from tmmax import design

   targets = design.compile_targets([design.spectral_target("R", np.linspace(450 * nm, 650 * nm, 21), 0.0, tol=0.01)])
   best = design.apply_result(stack, design.refine(stack, targets, bounds=(5 * nm, 300 * nm)))
   print(best.thickness / nm, tmmax.spectrum(best, wavelengths).R.mean())

Thick layers
------------

A substrate of a millimetre shows no interference in a real instrument. Mark it as incoherent and give the medium behind it:

.. code-block:: python

   plate = tmmax.make_stack(["Air", "TiO2", 1.52, "Air"], [60 * nm, 1e-3], incoherent=[False, True])
   print(tmmax.spectrum(plate, [550 * nm]).T)

Precision
---------

.. include:: _includes/precision_advice.rst

Where to go next
----------------

- :doc:`user_guide/which_api`: this API or ``tmm()`` from version 1.0?
- :doc:`user_guide/conventions`: signs, phases and shapes
- :doc:`user_guide/materials`: which data set for which wavelength
- :doc:`user_guide/index`: fields, solar cells, colour, ellipsometry, fits, tolerances, ultrafast mirrors
- :doc:`examples/index`: notebooks
