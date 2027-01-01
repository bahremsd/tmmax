Is the new core fast enough?
============================

Before the new core became the default of the new API it had to pass these limits against the kernel of version 1.0 on the same inputs (``benchmarks/suite.py``,
20 angles and 20 wavelengths). The numbers are in :doc:`../user_guide/benchmarks`.

.. list-table::
   :header-rows: 1

   * - Limit
     - Result on a processor
     - Decision
   * - run time at 10 layers at most 1.5 times that of version 1.0
     - 0.6 times in single precision, 0.4 times in double precision
     - passed
   * - run time at 100 layers and more at most 1.2 times
     - 0.1 to 0.2 times
     - passed
   * - memory of the gradient at most twice
     - 0.6 times
     - passed
   * - error at most 1.5 times that of version 1.0
     - double precision 0.9, 1.0 and 0.3 times at 10, 100 and 400 layers; single precision 0.7, 1.9 and 0.6 times
     - passed but for one case: 5e-5 instead of 3e-5 at 100 layers in single precision. Both are rounding noise of random sign, and the largest error of all
       cases is smaller than before.
   * - option to trade time for memory
     - ``remat=True`` halves the memory of the gradient and costs up to 20 % time
     - available in the core, off by default

The same programs ran on a cluster node (Intel Xeon Gold 6248, 4 cores) and on a graphics card (Tesla T4), with JAX 0.12.2, from 2 to 400 layers and from 200 to
100 000 points. Every number is the new core divided by version 1.0:

.. list-table::
   :header-rows: 1

   * - Ratio
     - 4 cores, single
     - 4 cores, double
     - Tesla T4, single
     - Tesla T4, double
   * - run time, up to 10 layers
     - 0.07 to 0.59
     - 0.25 to 0.67
     - 0.03 to 0.16
     - 0.10 to 0.48
   * - run time, 100 and 400 layers
     - 0.02 to 0.30
     - 0.11 to 0.44
     - 0.04 to 0.14
     - 0.07 to 0.31
   * - run time of the gradient
     - 0.07 to 0.35
     - 0.10 to 0.28
     - 0.12 to 0.19
     - 0.09 to 0.18
   * - memory of the gradient
     - at most 0.59
     - at most 0.59
     - at most 0.41
     - at most 0.49
   * - largest error
     - 0.7 to 1.9
     - 0.3 to 2.4
     - 0.5 to 2.0
     - 0.5 to 2.3

Time and memory pass everywhere. The limit of 1.5 for the error is passed up to 10 layers and missed by single cases above: both codes are then at the level of
rounding (below 2e-4 in single and 3e-13 in double precision), and which of the two is closer changes from case to case.

Decision: the new core is the default of ``tmmax.spectrum``. There is no ``method="transfer"`` in the new API. ``tmm()`` keeps its own kernel, so its numbers do not
change; ``tmm(..., method="stable")`` uses the new one.

Padding a stack with layers of zero thickness costs as much as real layers. Needle optimization therefore uses sizes of ``tmmax.perf.bucket_size`` and compacts the
design from time to time.
