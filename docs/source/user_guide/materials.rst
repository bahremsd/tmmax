Materials
=========

What a medium can be
--------------------

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import numpy as np
   import tmmax
   from tmmax import io, materials as mat

   film = mat.from_arrays([400, 600, 800], [1.95, 1.90, 1.88], [0.01, 0.0, 0.0], unit="nm", name="my film")
   stack = tmmax.make_stack(["Air", "Ag_Jiang2016", 1.46, 2.1 + 0.01j, film, mat.Cauchy(a=1.45, b_um2=0.0035)], [20e-9, 50e-9, 50e-9, 80e-9])

========================================  ====================================================================
Kind                                      Example
========================================  ====================================================================
name from the database                    ``"Si_Green2008"``
number                                    ``1.46``, ``2.1 + 0.01j``
table in memory                           ``mat.from_arrays(...)``
dispersion formula                        ``mat.Cauchy``, ``mat.Sellmeier``, ``mat.DrudeLorentz``, ``mat.TaucLorentz`` ...
file                                      ``io.from_file("film.txt", ...)``, :doc:`user_materials`
refractiveindex.info                      ``"ref.info-[main, SiO2, Malitson]"``
mixture, alloy, temperature               ``mat.mixture``, ``mat.composition_series``, ``mat.ThermoOptic``
========================================  ====================================================================

Two families of names
---------------------

Names such as ``"SiO2"`` belong to version 1.0. Their numbers never change, also where a better table exists. Names with an author and a year, such as
``"SiO2_Malitson1965"``, were added in version 2.0; they state their source and their licence. Use these in new work.

.. code-block:: python

   io.list_materials()[:5]
   print(io.describe("Si_Green2008"))
   io.search("silver")
   io.suggest("Si02")                          # a zero instead of an O

Choosing a data set
-------------------

* **Look at the range.** Outside its table a material keeps the value at the end. :doc:`data_limits` lists the gaps of the old tables: ``"Si"`` starts at
  2 micrometres, so use ``"Si_Green2008"`` in the visible.
* **Film or crystal?** A table of a crystal describes an evaporated film badly. The index of an oxide film is lower than that of the crystal, and the loss of a
  metal film is higher.
* **Glass.** ``"SiO2"`` is an absorbing film in the infrared. For a substrate take ``"SiO2_Malitson1965"`` or ``"NBK7_Schott"``.
* **Derivatives.** Phase derivatives (:doc:`ultrafast`) and gradients with respect to the wavelength need smooth data. Prefer formulas, or
  ``from_arrays(..., interp="pchip")``.

.. code-block:: python

   wl = np.linspace(450e-9, 750e-9, 7)
   for name in ("TiO2", "SiO2", "SiO2_Malitson1965"):
       print(name, np.round(mat.nk(io.load_builtin(name), wl), 3))

Outside the table
-----------------

``extrapolation="clamp"`` (default) keeps the end value, ``"linear"`` goes on linearly and ``"nan"`` marks the points. ``tmmax.validate.check_inputs`` warns
about wavelengths outside a table before you compute.

.. code-block:: python

   safe = mat.from_arrays([400, 800], [1.9, 1.8], unit="nm", extrapolation="nan")
   print(mat.nk(safe, jnp.array([300e-9, 500e-9])))

Gradients with respect to n and k
---------------------------------

Every number in a material is a leaf of the stack. Build the material inside the function that you differentiate:

.. code-block:: python

   def transmittance(p):
       s = tmmax.make_stack([1.0, mat.Cauchy(a=p[0], b_um2=p[1]), 1.52], [300e-9])
       return tmmax.spectrum(s, wl).T.mean()

   print(jax.grad(transmittance)(jnp.array([1.9, 0.02])))

:doc:`fitting` uses this to find the parameters from a measurement.

refractiveindex.info
--------------------

The database is read from a fixed release, so a script gives the same numbers next year. A page is downloaded once and then comes from the cache.

.. skip: needs the network

.. code-block:: python

   gold = io.load_rii("main", "Au", "Johnson")
   stack = tmmax.make_stack(["Air", "ref.info-[main, Au, Johnson]", 1.52], [30e-9])

``python -m tmmax.io.rii fetch main Au Johnson`` fills the cache before you go offline, and ``TMMAX_OFFLINE=1`` forbids every download. Please cite the original
paper, which ``io.describe`` prints.

Mixtures and porous films
-------------------------

.. code-block:: python

   porous = mat.mixture([mat.constant(1.46), mat.constant(1.0)], [0.7, 0.3], model="bruggeman")
   print(mat.nk(porous, jnp.array([550e-9])))

Ideas for a quick check
-----------------------

``tmmax.plot.plot_nk(["TiO2"])`` draws a table. ``mat.kk_check`` tests whether n and k of a table belong together (Kramers-Kronig relation).

Examples
--------

- :doc:`../examples/materials_choose_dataset`
- :doc:`../examples/materials_old_vs_new_names`
- :doc:`../examples/materials_constant_notch`
- :doc:`../examples/materials_refractiveindex_info`
