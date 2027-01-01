From katmer to ``tmmax.design``
===============================

``katmer`` was a separate experiment for inverse design on top of tmmax. Its ideas now live in tmmax, and katmer gets no new features. Old releases stay on PyPI.

==================================================  =========  ==================================================================
katmer 1.0.0                                        Verdict    Now in tmmax
==================================================  =========  ==================================================================
``optimize_thickness``                              kept       ``tmmax.design.refine``
``optimize_refractive_index``                       kept       ``tmmax.fit.least_squares`` and ``tmmax.fit.pointwise_nk``
smoothing of n and k (``nk_post_processors``)       replaced   ``tmmax.fit.smoothness``
``generate_deposition_samples``                     replaced   ``tmmax.manufacturing.monte_carlo``, ``tmmax.design.robust_refine``
``thickness_initializer``                           replaced   ``tmmax.design.random_starts``, ``tmmax.design.multistart``
``tmm_u_pol_*``                                     replaced   ``tmmax.spectrum(..., polarization="u")``
``determine_coherency``                             kept       ``tmmax.make_stack(..., incoherent=...)``
``merge_*``, ``Light``, ``plots.py``                dropped    ``tmmax.Stack`` and plain arrays
``objective_to_function`` (used ``eval``)           dropped    ``tmmax.design.spectral_target``, ``tmmax.design.merit``
==================================================  =========  ==================================================================

The machine-learning models of katmer were not moved.
