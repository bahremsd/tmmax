Numerical contract and golden tests
===================================

This page is the executable form of decision D1 in the project roadmap: old public
functions keep their numbers. Golden-master tests freeze the outputs of GitHub master
``dc4b904`` and compare every run against them.

Tolerance tiers
---------------

.. list-table::
   :header-rows: 1

   * - Tier
     - When
     - Rule
   * - T1
     - same jax, jaxlib, platform and x64 flag as the manifest; status ``ok``
     - bit-identical
   * - T2 (float32)
     - another JAX version or platform
     - abs <= 1e-5 (<= 10 layers), <= 1e-4 (<= 100), <= 3e-4 (<= 1000) on R and T
   * - T2-rel
     - 1e-30 < T < 1e-3
     - ``|dT| <= 1e-3*T`` (float32), ``<= 1e-9*T`` (x64)
   * - x64
     - float64 runs (only after FIX-01)
     - <= 1e-10 across versions, <= 1e-12 against a float64 reference
   * - T3
     - a new engine wants to become a default
     - err_new <= 1.5*err_old + 1e-7 against a float64 reference
   * - known_bug
     - the output is wrong today
     - compared only to the stored reference, as a strict xfail
   * - always
     - integer/bool/string outputs, shapes, dtypes
     - exact

The helpers live in ``tests/_contract.py``; known bugs are in
``tests/known_bugs.py``. A case is recorded with x64 off, so the x64 CI job skips the
golden comparisons with a reason that names FIX-01 (x64 golden files arrive with FIX-01).

Current ``known_bug`` golden cases (each is a strict xfail and stores a Byrnes reference):

.. list-table::
   :header-rows: 1

   * - Case
     - Bug id
     - Fix
   * - ``G7_grazing``
     - ``grazing_90``
     - FIX-02
   * - ``G8_tir_s``, ``G8_tir_p``
     - ``tir_exit``
     - FIX-02
   * - ``G8_incoh_absorbing_s``, ``G8_incoh_absorbing_p``
     - ``incoh_absorbing``
     - FIX-03
   * - ``G8_thick_absorber_s``, ``G8_thick_absorber_p``
     - ``thick_absorber_nan``
     - FIX-04
   * - ``G8_deep_stack``
     - ``deep_stack_nan``
     - FIX-04
   * - ``G8_x64_crash``
     - ``x64_crash``
     - FIX-01

Measured cross-version numbers
------------------------------

Guide TEST-01 step 9 asks for the largest R and T difference on jax 0.5.0 and on the
PyPI 1.1.4 wheel. On the recording machine neither artifact was usable (no working jax
0.5.0 environment and no PyPI 1.1.4 package code), so those checks are deferred; the
exact commands are in the TEST-01 ``DEFERRED.md``. The float32 suite passes T1 on the
recording platform (jax 0.12.0.1, CPU). The panel's earlier probes measured 4.6e-6
(README stack) and 5.5e-5 (200 layers) between jax 0.5.0 and 0.12, and 0.34-0.44 on the
PyPI 1.1.4 wheel.

What is frozen
--------------

- ``tests/golden/manifest.json``: provenance (baseline git SHA, upstream label
  ``dc4b904``, python/numpy/jax/jaxlib, backend, x64, Byrnes ``tmm`` version, an SHA-256
  of the tracked nk files) and one entry per case with status, bug id, layer count, the
  RNG flag and a content hash.
- ``tests/golden/data/<id>.npz``: the arrays. A ``known_bug`` file also stores
  ``ref_R`` and ``ref_T`` from Byrnes ``tmm`` 0.2.0 in float64. The reference uses nk
  from tmmax's own ``create_nk_list``, angles in radians, the same length unit for film
  thickness and wavelength, semi-infinite ends, and maps ``coherency_list`` 1
  (incoherent) to Byrnes ``'i'``.

Rules
-----

- Add a golden case before fixing a bug: the PR checklist line is **"golden case exists
  before the fix"**.
- A confirmed outside bug gets a test named ``test_issue_NN_*`` (for example
  ``test_issue_44_identical_layers``).
- Never edit the frozen files by hand and never record from branch code or a PyPI wheel.

Add a case
----------

1. Add a :class:`Case` to ``tests/golden/cases.py`` with a unique id, the public
   function it covers, a runner name, its inputs, status and layer count.
2. If a new runner is needed, add it to ``tests/golden/runners.py`` so it returns a flat
   ``dict`` of NumPy arrays.
3. Re-record only the new case from a baseline worktree:

   .. code-block:: bash

      git worktree add /tmp/tmmax-baseline 72617e8040987cd22566cb9c4d79432e4e1a599e
      python tools/regen_golden.py --source /tmp/tmmax-baseline \
          --expect-sha 72617e8040987cd22566cb9c4d79432e4e1a599e \
          --why "add <case id>" --only <case id>

4. Run ``pytest -m golden`` on the branch. Every ``ok`` case must pass T1; if one does not,
   stop and report instead of re-recording.

Flip a known bug
----------------

1. Set ``fixed_in = "X.Y.Z"`` (the next release) on the bug in ``tests/known_bugs.py``.
2. Re-record only its case (the recorder now stores the fixed output plus the Byrnes
   reference).
3. Add a "Changed results" entry to ``CHANGELOG.md`` with the case id and the before and
   after numbers, on a line containing ``->``. ``tests/test_changelog.py`` checks this.

Regenerate
----------

``tools/regen_golden.py`` is the only writer and is never run in CI. It refuses to run
when the source git SHA or the imported ``tmmax.__file__`` is not the baseline. The
content hash hashes sorted keys, dtype, shape and raw bytes (not zip bytes); two runs with
``PYTHONHASHSEED=0`` and ``4242`` produce identical hashes. ``material_distribution_to_set``
is frozen as a canonical name -> index mapping, never as set order.

Reference tests
===============

The golden tests freeze behaviour, including wrong behaviour. ``tests/reference/``
checks physics instead, against independent references. It has three kinds of case:

* **analytic** - a closed form in ``tests/reference/formulas.py`` (float64 NumPy,
  no ``jax`` and no ``tmmax``). Every analytic expected value is computed at test
  time from the ``nk`` that ``create_nk_list`` returns live, or from a
  synthetic constant-index table (``tests/reference/synthetic.py``) that is fed
  through the same kernel. ``formulas.py`` is itself checked against live Byrnes
  ``tmm`` 0.2.0 (``coh_tmm`` / ``inc_tmm``) at ``1e-12`` in
  ``test_formulas.py``; that self-check is not slow.
* **cross_code** - a frozen Byrnes ``tmm`` 0.2.0 float64 result in
  ``tests/reference/data/<id>.npz`` with a provenance ``<id>.json``. The
  generator feeds the *same* ``nk`` (``create_nk_list`` upcast to complex128) to
  both codes.
* **known_bug** - one strict-xfail test per bug id in ``tests/reference/test_known_bugs.py``.
  It asserts finiteness first, then the correct physics, and is pinned to the
  exception class seen today.

Tolerances come only from ``tests/_contract.py`` (``assert_tier``, the T2 tiers by
layer count, T2-rel and the ``X64_REF`` / ``X64_XVER`` limits); bug markers come
only from ``tests/known_bugs.py`` (``@known_bug``). There is no second xfail
mechanism and no per-case tolerance number.

Register a case
---------------

Add a :class:`reference.registry.RefCase` to ``tests/reference/cases_core.py``
(an area module may register its own cases the same way). A case names its stack
(database materials or synthetic constants), thicknesses in metres, wavelengths
in metres, angles in radians, ``"s"``/``"p"`` polarization, and ``n_layers``
(which picks the T2 tier). Set ``bug=`` for a known bug or ``requires=`` (for
example ``"CORE-07"``) to skip a case until that output exists. ``register``
raises on a duplicate id.

Generate cross-code references
------------------------------

``tools/make_reference_tmm.py`` is manual and never runs in CI:

.. code-block:: bash

   python tools/make_reference_tmm.py

It writes ``tests/reference/data/<id>.npz`` (``R``, ``T``, ``nk``) and a JSON
provenance with ``case_id``, ``code`` (``tmm 0.2.0``), ``dtype``, ``nk_source``
(including the git HEAD), ``numpy``, ``generator``, ``created`` and
``content_sha256``. The total size must stay under 1 MB.

``test_vs_tmm.py`` compares the live ``nk`` with the stored ``nk`` before it
compares R and T, and fails with a clear "nk mismatch" otherwise. The data are
generated in float32 today, so after FIX-01 the owner must **regenerate
``tests/reference/data/`` under ``JAX_ENABLE_X64=1``** with the same generator:
the x64 reference limit (``1e-12``) requires the stored nk to be float64.

Flip a known bug
----------------

The same procedure as the golden cases: the FIX PR sets ``fixed_in`` on the bug
in ``tests/known_bugs.py``, the reference test now passes, the golden case flips,
and the CHANGELOG gets a "Changed results" entry with before and after numbers.
The reference suite reuses the bug ids, so one flip updates both suites.
