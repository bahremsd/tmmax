Stacks, materials and spectra (new API)
=======================================

The new API separates *building* a stack from *solving* it. ``make_stack`` is the only function that reads
names and files; everything after it is pure, so ``jax.jit``, ``jax.vmap`` and ``jax.grad`` work on the whole call.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import tmmax

   stack = tmmax.make_stack(
       ["Air", "TiO2", 1.46, tmmax.materials.constant(2.05 + 0.01j), "SiO2"],
       thickness=[60e-9, 90e-9, 40e-9],
   )
   wavelengths = jnp.linspace(400e-9, 800e-9, 201)
   angles = jnp.deg2rad(jnp.array([0.0, 30.0, 60.0]))

   tmmax.validate.check_inputs(stack, wavelengths, angles)            # friendly errors, once
   s = tmmax.spectrum(stack, wavelengths, angles, polarization="s")   # s.R, s.T, s.A: (3, 201)
   both = tmmax.spectrum(stack, wavelengths, angles, polarization="both")  # both.s, both.p

   def mean_reflectance(d):
       return tmmax.spectrum(stack.with_thickness(d), wavelengths).R.mean()

   gradient = jax.grad(mean_reflectance)(stack.thickness)

Units and conventions
---------------------

Lengths are metres, angles radians, and the index is ``n + i k`` with ``k > 0`` for loss. ``tmmax.units`` has
``nm``, ``um``, ``deg`` and converters for eV and 1/cm. ``xi = n0 sin(theta0)`` may be given instead of angles.

Materials
---------

A layer is a database name, a number, or a material object:

- ``tmmax.materials.constant(n, k)``: a constant index;
- ``tmmax.materials.from_arrays(wavelength, n, k, unit="nm")``: a measured table;
- ``tmmax.io.load_builtin("SiO2")``: a packaged table as an object, with the bits of the 1.x path.

``n`` and ``k`` are separate real leaves, so gradients with respect to them are plain real numbers. Use
``stack.with_materials([...])`` to put parameters into a stack inside a function that you differentiate.

Thick layers
------------

``incoherent=[False, True, False]`` marks a thick layer in which only intensities add. Any pattern works;
``spectrum`` then has ``r = t = None``. ``tmmax.thick_substrate(..., n_orders=2)`` keeps only the first round
trips of a single thick layer.

Speed
-----

- The first call compiles. Later calls with the same shapes reuse the program, also when thicknesses,
  material parameters or the layout change.
- ``tmmax.tabulate(stack, wavelengths)`` evaluates the materials once for a fixed grid.
- ``chunk_size=`` bounds the memory of large grids; ``paired=True`` solves ``(wavelength_i, angle_i)`` pairs.

Your own materials
------------------

See :doc:`user_materials`.
