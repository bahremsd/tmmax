.. _byrnes_compat:

Byrnes ``tmm`` compatibility layer
==================================

``tmmax.compat.tmm`` is a thin adapter with the names, positional argument order
and units rules of `Byrnes tmm 0.2.0
<https://github.com/sbyrnes321/tmm>`_.  It runs on the new core and returns every
result key of the original.

Change one line
---------------

A script written for Byrnes needs one change::

    import tmmax.compat.tmm as tmm

    n_list = [1.0, 2.2 + 0.1j, 1.5]
    d_list = [float("inf"), 200.0, float("inf")]  # nm
    result = tmm.coh_tmm("s", n_list, d_list, 0.0, 550.0)  # th_0 in radians, lam in nm
    print(result["R"], result["T"])

Only the import changes; ``n_list``, ``d_list``, ``th_0`` (radians) and
``lam_vac`` keep Byrnes' meaning.  Any length unit is accepted as long as
``d_list`` and ``lam_vac`` use the same one: only ``d / lambda`` matters.

Supported functions and keys
----------------------------

.. list-table::
   :header-rows: 1

   * - Function
     - Returns
   * - ``coh_tmm``, ``coh_tmm_reverse``
     - ``r t R T power_entering vw_list kz_list th_list`` and the inputs
   * - ``unpolarized_RT``
     - ``R T``
   * - ``ellips``
     - ``psi Delta`` in radians, with Byrnes' sign of ``Delta``
   * - ``position_resolved(layer, distance, data)``
     - ``poyn absor Ex Ey Ez``
   * - ``absorp_in_each_layer(data)``
     - absorbed fraction per medium, sum 1
   * - ``find_in_structure``, ``find_in_structure_with_inf``, ``layer_starts``
     - positions in the stack
   * - ``inc_tmm``
     - ``R T VW_list power_entering_list stackFB_list coh_tmm_data_list coh_tmm_bdata_list`` and the index tables
   * - ``inc_absorp_in_each_layer(data)``
     - absorbed fraction per medium of a partly coherent stack

``absorp_analytic_fn`` and ``inc_find_absorp_analytic_fn`` are not provided. Use ``tmmax.fields.absorption_coefficients``.
The result echoes your own (unscaled) inputs, in your units.

Precision
---------

By default tmmax runs in float32 and the adapter warns once per process.  In
float32, ``R`` and ``T`` agree with Byrnes ``tmm`` to about ``1e-5`` for up to
about 10 layers (about ``3e-4`` at 1000 layers).  Set ``JAX_ENABLE_X64=1`` before
importing JAX for float64 agreement (``1e-12`` against Byrnes).  The adapter
never changes the JAX configuration itself.

Speed and sweeps
----------------

The adapter is an edge: every call dispatches to a jitted kernel, and a new
layer count compiles once (roughly one second per new layer count).  A Python
loop of thousands of wavelengths is therefore slow.  Use ``tmmax.spectrum`` for
sweeps, ``jit``, ``vmap`` and ``grad``.

Differences from Byrnes
-----------------------

- float32 by default (see above);
- one wavelength and one angle per call, as in the original;
- there is no opacity clamp. ``vw_list`` stays finite for any thickness, and ``R`` and ``T`` agree;
- complex incidence media, complex ``th_0`` and total reflection work as in the original.

See :doc:`../migration/index` for the table that translates Byrnes' names to the tmmax API.
