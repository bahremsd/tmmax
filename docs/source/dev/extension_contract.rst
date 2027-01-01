Package layers and the extension contract
=========================================

New code lives in new sub-packages beside the frozen legacy modules. A package imports only from the
layers below it. ``lint-imports`` (import-linter, configured in ``pyproject.toml``) fails CI when a rule
is broken, and ``tests/test_layout_rules.py`` checks the same rules without extra tools.

.. list-table::
   :header-rows: 1

   * - Layer
     - Packages
     - May do
   * - L0
     - ``core``
     - pure JAX kernels
   * - L1
     - ``materials``, ``stack``, ``units``, ``spectra``
     - pure data types and pure functions; packaged tables are read by small cached loaders
   * - L2
     - ``io``
     - files, caches, network
   * - L3
     - ``api``, ``validate``, ``compat``
     - the edge: name lookup, friendly errors; ``spectrum()`` itself is pure
   * - L4
     - ``fields``, ``pv``, ``ellipsometry``, ``ultrafast``, ``optim``, ``fit``, ``color``, ``measurement``,
       ``manufacturing``, ``design``, ``experimental``
     - pure functions of a ``Stack``, arrays or a ``CoreResult``
   * - L5
     - ``plot``
     - matplotlib, imported lazily
   * - L6
     - ``apps``
     - command line

Legacy facades (``tmm.py``, ``angle.py``, ``wavevector.py``, ``fresnel.py``, ``reflect_transmit.py``,
``cascaded_matmul.py``, ``data.py``, ``analysis.py``, ``plots.py``) keep their paths and maths for all of
version 1. They may call new code. New code never imports them.

Rules
-----

0. An L4 package takes a ``Stack``, arrays or a ``CoreResult``. It never loads data and never imports
   ``tmmax.io``.
1. Every derived quantity is a pure function of a ``CoreResult`` (or ``LayerAmplitudes``) and grids. No
   I/O, no plotting, no warnings.
2. Need amplitudes: ask the core with the static ``outputs=`` set. Need both polarizations:
   ``polarization="both"``. Need derivatives: ``jax.jacfwd`` or ``jax.grad`` through the pure chain.
3. New features start in ``tmmax.experimental`` unless their guide says otherwise, and move to a stable
   path after one minor release with users and golden tests.
4. ``tmmax.optim`` imports none of ``core``, ``materials``, ``stack`` or ``io``. Domain packages never
   import ``tmmax.fit`` or ``tmmax.design``.

Where does my file go?
----------------------

- It does heavy maths on layers: ``core``.
- It describes what a material is: ``materials``. It reads a file or the network: ``io``.
- It turns user input into a ``Stack``: ``stack`` or ``api``.
- It turns a result into a physical quantity: the matching L4 package.
- It draws: ``plot``.

Every module below these packages defines ``__all__``. Every new public top-level name gets one line in
``tmmax/__init__.py::_LAZY``; nothing is imported eagerly, so ``import tmmax`` stays free of JAX.
