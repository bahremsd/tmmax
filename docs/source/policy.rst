Compatibility and deprecation policy
====================================

This page states what users can rely on across tmmax releases, how a confirmed bug fix may
change numbers, and how new behaviour and deprecations arrive. It is the public form of the
project's binding decisions D1 and D3. If a release note contradicts this page, the release
note is wrong.

What will not change
--------------------

Every existing public function keeps its module path, name, argument names, argument order,
defaults, return container (a plain tuple), shapes and default dtype. Shapes are
``(n_angles, n_wl)`` and the default dtype is float32 (float64 with JAX x64 enabled).
This held in 1.x and it holds in all of 2.x.

Same input gives the same output, measured with the tolerance tiers below. Results may change
only for a bug fix that this policy allows.

Tolerance tiers
---------------

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Tier
     - When
     - Requirement
   * - T1
     - old functions, default options, same jax/jaxlib/platform, outside known-bug cases
     - bit-identical
   * - T2 (float32)
     - across JAX versions, or after harmless op re-ordering
     - absolute error on R and T of at most 1e-5 (up to 10 layers), 1e-4 (up to 100 layers),
       3e-4 (up to 1000 layers)
   * - T2-rel
     - very small T
     - ``|ΔT| <= 1e-3*T`` in float32, ``|ΔT| <= 1e-9*T`` in x64
   * - x64
     - float64 runs
     - at most 1e-10 across versions; at most 1e-12 against the float64 reference
   * - T3
     - before a new engine may become the default anywhere
     - error against the float64 reference at most ``1.5 x old error + 1e-7``
   * - known_bug
     - cases that are wrong today (TIR, NaN, incoherent absorption, x64 crash)
     - compared to the reference answer, never to old outputs

Gradient checks use central finite differences with 1e-3 relative tolerance in float32 and
1e-6 in x64.

How a bug fix is allowed
------------------------

A confirmed bug is fixed in the default path. Each fix needs all three of:

1. a golden case that flips from ``known_bug`` to ``fixed_in``;
2. an independent reference (Byrnes ``tmm`` 0.2.0 in float64, or the NumPy oracle);
3. a CHANGELOG entry under **Changed results** with before and after numbers, for example
   ``- <golden case id>: <what> before 0.959 -> after 0.993 (reference 0.993, source: oracle)``.

Outside the tolerance tiers above, only a bug fix that meets these three conditions may change
an existing number.

How new things arrive
---------------------

Everything else that is new comes through new functions or modules, or through new
keyword-only arguments whose default keeps the old behaviour. An argument is never added as a
positional parameter and never changes an existing default inside 2.x. A planned default change
warns with ``FutureWarning`` first.

Examples are ``incoherent=`` next to ``coherency_list`` and the opt-in ``method=`` of ``tmm``.

Deprecation
-----------

A deprecated name still works and warns. A deprecation has:

- a ``DeprecationWarning`` that names the replacement, emitted with ``stacklevel=2`` so it is
  attributed to the caller;
- a ``.. deprecated::`` note in the docstring that names the version and the replacement;
- a line in the CHANGELOG under **Deprecated**;
- removal only after at least 2 minor releases **and** at least 12 months, and never in a patch
  release.

Nothing in the API of version 1 is deprecated by the current plan.

Supported versions
------------------

- 2.0.0 follows 1.1.4 and requires Python >= 3.11. The functions of version 1 are still there.
- 1.1.4 and older versions receive no fixes. The package 1.1.4 on PyPI gives wrong results for stacks of two or more layers.
- A 3.0 that removes anything is announced 12 months ahead.

Exact old numbers
-----------------

There is no ``tmmax.legacy`` copy of old code. To reproduce the exact numbers of a past
release, pin it, for example ``tmmax==2.0.0``.

Odd but documented behaviour
----------------------------

These behaviours are documented and are not bugs:

- the ``thickness_sensitivity`` sampler;
- clamping of n and k outside the data range;
- ``coherency_list``, where 1 means incoherent.

They stay as they are. Clean new functions or keywords are added next to them; existing names
are not deprecated for being odd.

Warnings
--------

Warnings are emitted at the edge of the code, never inside code that JAX traces: a warning
fired at trace time would fire once and then hide. Deprecations use ``DeprecationWarning``;
planned default changes use ``FutureWarning``. The test suite turns ``DeprecationWarning``
from the ``tmmax`` package into an error, so internal code cannot rely on a deprecated name.
