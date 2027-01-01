Optimisation building blocks
============================

``tmmax.optim`` holds small, pure optimisers. They know nothing about optics: you give them a function
``fn(params, data)`` and a :class:`ParamSpace` that says which parameters are free and in which bounds.

Parameters, bounds and scales
-----------------------------

.. code-block:: python

   import jax.numpy as jnp
   from tmmax.optim import Param, make_space

   params0 = {"d": jnp.array([80e-9, 120e-9, 80e-9]), "n": 2.1}
   space = make_space(params0, {
       "d": Param(lower=10e-9, upper=300e-9, link=["H", "L", "H"]),   # two free thicknesses
       "n": Param(fixed=True),
   })

A thickness is about 1e-7 and an index about 1, so every solver works on scaled internal variables. ``scale="auto"`` takes
the power of ten of the start value. ``transform="auto"`` uses a sigmoid for two bounds and softplus for one; these can
approach but not reach a bound. Use ``transform="box"`` when a value may end exactly on its bound.

Least squares
-------------

``lm_fit(fn, params0, data, specs)`` minimises the sum of squares of the residuals and returns the result and its
covariance. ``levenberg_marquardt`` and ``covariance`` are the pure parts, for use inside ``jit``. Fit in float64
(``jax.config.update("jax_enable_x64", True)``).

.. list-table:: Status codes of ``OptResult``
   :header-rows: 1

   * - Status
     - Meaning
   * - ``CONVERGED``
     - a tolerance was met
   * - ``MAX_STEPS``
     - the step limit was reached (always the case for fixed-step optimisers)
   * - ``STALLED``
     - no step lowers the cost any more
   * - ``NON_FINITE``
     - the function returned NaN or infinity

Global search
-------------

Interference makes a thickness fit multi-modal. ``grid_scan`` finds the best valleys on a coarse thickness grid (step
below a quarter of the fringe period ``wavelength / (2 n)``) and ``multistart`` polishes them. ``random_starts`` fills a box.
``differential_evolution`` and ``memetic`` search without a good start; ``memetic`` polishes its best members with
gradients.

Terms
-----

A :class:`Term` is one target: ``fn(obs, data)``. ``objective(terms, obs)`` adds scalar terms and ``residuals`` stacks residual
terms, so many targets share one solver call. ``union_grid`` merges their wavelength and angle grids. ``smooth_max``,
``smooth_min``, ``softplus_hinge`` and ``power_mean`` are differentiable replacements for worst-case values.

Other optimisers
----------------

.. list-table::
   :header-rows: 1

   * - Function
     - Needs
     - Kind
   * - ``optax_minimize``, ``optax_lbfgs``
     - ``pip install "tmmax[fit]"``
     - pure, fixed number of steps
   * - ``scipy_minimize``, ``scipy_least_squares``
     - ``pip install scipy``
     - host loop, not jittable
   * - ``optimistix_least_squares``
     - ``pip install optimistix``
     - pure
   * - ``evosax_minimize``
     - ``pip install evosax``
     - pure, population based
