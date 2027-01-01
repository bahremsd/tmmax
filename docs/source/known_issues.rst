Known issues and affected versions
==================================

This page lists known correctness problems and important data limits by version and regime.
It states facts, scope, and what to do. Absolute error means ``|R_tmmax - R_reference|``
(R and T are between 0 and 1).

PyPI 1.1.4 correctness notice
-----------------------------

The PyPI 1.1.4 wheel was built from older code than the 1.1.4 code on GitHub, so the fixes
for #44 (layer-matrix product) and #45 (a transpose in ``add_material_to_nk_database``,
with five transposed ``Kischkat_*`` data files) were not in it.

- **Affected:** installed with ``pip install tmmax`` from 2025-10-16 until the release of
  2.0.0, AND (a coherent stack with 2 or more layers, OR a ``Kischkat_*`` material, OR
  ``add_material_to_nk_database``).
- **Not affected:** single-layer results, and installs from GitHub master.
- **Error size:** up to 0.34 absolute in R on the README stack; up to 0.49 measured on
  other stacks. Do not assume your stack is smaller.
- **What to do:** run ``pip install -U "tmmax>=2.0.0"``, re-run multilayer results, and
  compare any results used in a paper or thesis with the new ones.
- **Help:** if you need help checking results, open an issue or write to us.

Wrong numbers
-------------

.. list-table::
   :header-rows: 1
   :widths: 20 14 24 16 14 18 8

   * - Symptom
     - Versions
     - Regime
     - Error size
     - Fixed in
     - Workaround
     - Issue
   * - Wrong multilayer R/T
     - PyPI 1.1.4 only
     - coherent, 2+ layers
     - up to 0.34 on the README stack; up to 0.49 measured on other stacks
     - 2.0.0
     - upgrade to 2.0.0
     - #44
   * - Wrong TIR/evanescent exit branch
     - <= 1.1.4
     - exit medium n below incident n sin(theta); 90 degree gives T = -1e-7
     - R 0.993 vs 0.959 (Byrnes tmm reference); SPR dip missing, \|ΔR\| up to 0.887
     - 2.0.0
     - upgrade to 2.0.0
     - -
   * - Incoherent pass factor off by one
     - <= 1.1.4
     - absorbing incoherent layer
     - T off by up to 0.58, even negative
     - 2.0.0
     - upgrade to 2.0.0
     - -

Gradients at the critical angle and at 90 degrees
-------------------------------------------------

The R/T values are correct since 2.0.0, but their angle derivative is not everywhere
finite or correct:

- **At exactly the critical angle** ``theta_c = arcsin(Re(n_exit) / Re(n_0))`` the angle
  gradient is ``±inf`` (the ``arcsin`` term is at its branch point). Put the angle a few
  ulp away from ``theta_c``.
- **At exactly 90 degrees** (``float32(pi/2)``) the angle gradient is ``NaN`` because
  ``d/dtheta arcsin(sin theta)`` is ``-inf`` there. The forward values are correct
  (``R = 1``, ``T = 0``).
- **Above ``theta_c`` with a lossless exit**: the angle gradient is finite but has the
  wrong sign. Measured on glass | Au 45 nm | water (1.333, lossless), p, 75 deg, 633 nm:
  autodiff gives ``dR/dtheta = -4.32`` while a central finite difference gives
  ``+6.83`` (both float32 and x64). The cause is JAX's reverse-mode derivative of the
  complex ``arcsin`` on its branch cut, which is not the true slope. With a **lossy**
  exit (1.333 + 0.01i) the same 75 deg autodiff and finite difference agree
  (5.7957 vs 5.7957 in both modes). Thickness gradients are unaffected. Check angle
  derivatives above ``theta_c`` with a central finite difference, not with autodiff
  alone.

NaN or crash
------------

.. list-table::
   :header-rows: 1
   :widths: 20 14 24 16 14 18 8

   * - Symptom
     - Versions
     - Regime
     - Error size
     - Fixed in
     - Workaround
     - Issue
   * - NaN
     - <= 1.1.4
     - thick absorbers (Ge 50 µm), 400+ layer float32 mirrors
     - NaN
     - 2.0.0
     - upgrade to 2.0.0
     - -
   * - Crash with x64
     - <= 1.1.4
     - ``jax_enable_x64=True``
     - exception
     - 2.0.0
     - upgrade to 2.0.0
     - #48
   * - Scalar-shaped polarization gives NaN
     - <= 1.1.4
     - 0-d polarization input
     - NaN
     - 2.0.0
     - upgrade to 2.0.0
     -
   * - Float32 reflectance vs Byrnes in TIR at N = 6
     - all
     - float32 only; x64 agrees within 3e-7; 600 nm, 78/79/81 deg
     - \|dR\| up to 1.41e-5 (78 deg 1.22e-5, 79 deg 1.01e-5, 81 deg 1.41e-5)
     - open (found by PERF-02; no fixing issue assigned)
     - use x64 (``jax_enable_x64=True``) for these points
     - -
   * - Float32 reflectance close to 90 degrees on a GPU
     - all, only the functions of version 1.0 (``tmmax.tmm`` and the vectorized ones)
     - float32 only; one interface at 89 deg, p polarization, Tesla T4
     - \|dR\| 2.2e-5 (on a CPU below 1e-5)
     - not planned: the formulas of version 1.0 are frozen
     - ``tmmax.spectrum``, or x64
     - -

Data
----

See :doc:`user_guide/data_limits` for the bundled tables' measured ranges, lossy defaults and flags.

.. list-table::
   :header-rows: 1
   :widths: 20 14 24 16 14 18 8

   * - Symptom
     - Versions
     - Regime
     - Error size
     - Fixed in
     - Workaround
     - Issue
   * - Transposed data
     - PyPI 1.1.4 only
     - ``Kischkat_*``, ``add_material_to_nk_database``
     - wrong n,k
     - 2.0.0
     - upgrade to 2.0.0
     - #45
   * - Default SiO2 / Ta2O5 too lossy
     - all
     - thin-film filters
     - k about 1.9e-3 and 1.1e-2
     - data unchanged; better data sets have their own names
     - use ``"SiO2_Malitson1965"``, ``"SiO2_sputter_Lemarchand2013"`` or ``"Ta2O5_evap_Franta2015"``, see :doc:`user_guide/materials`
     - -
   * - "Si" data only 2-20 µm, clamped outside
     - all
     - visible wavelengths
     - silently constant n,k
     - not a bug (documented clamping); since 2.0.0 the default warns, ``out_of_range="error"`` raises and ``"nan"`` marks the columns
     - use "Si" only inside 2-20 µm, or pass ``out_of_range="clamp"`` to silence the warning
     - -

A wavelength outside a material table is clamped to the table end, not extrapolated.
``tmm()`` reports it by default with one ``UserWarning`` per material and calling line
(``-W error`` makes it an exception). Use ``out_of_range="error"`` to stop before the
solver, ``"nan"`` to mark only the outside wavelength columns, or ``"clamp"`` for the old
silent behaviour. A wavelength exactly at a table end is inside. ``interpolate_nk()``
instead extrapolates linearly by default; see :doc:`user_guide/conventions` for the three
``interpolate_nk`` options.

Clamping of n,k outside the data range and the ``thickness_sensitivity`` sampler
are documented behaviour, not bugs.

How to check your version
-------------------------

.. note::

   1.1.4 installed from PyPI and 1.1.4 installed from GitHub both print ``1.1.4``,
   so check how you installed:

   - ``pip install tmmax`` installs the package from PyPI.
   - ``pip install .`` (from a clone) or ``pip install git+...`` installs from a
     GitHub/source checkout.

   Check the version:

   .. code-block:: text

      python -c "import tmmax; print(tmmax.__version__)"

   Upgrade to 2.0.0:

   .. code-block:: text

      pip install -U "tmmax>=2.0.0"

Measured accuracy
-----------------

The :ref:`accuracy page <accuracy>` reports measured float32 and x64 errors from
1 to 1000 layers against a float64 oracle and Byrnes ``tmm``, and lists the same
known failure cases with the release that fixed each one.
