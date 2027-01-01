Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz, 4 cores; cpu: cpu; jax 0.12.2, tmmax 1.2.0.dev0, single precision.

.. list-table::
   :header-rows: 1

   * - Task
     - Layers
     - Wavelengths
     - ``scan`` (ms)
     - ``associative`` (ms)
     - Ratio
   * - forward
     - 100
     - 1
     - 0.0279
     - 0.0342
     - 0.81
   * - forward
     - 100
     - 100
     - 0.451
     - 0.623
     - 0.72
   * - forward
     - 1000
     - 1
     - 0.0929
     - 0.127
     - 0.73
   * - forward
     - 1000
     - 100
     - 2.96
     - 2.59
     - 1.1
   * - forward
     - 10000
     - 1
     - 0.681
     - 0.905
     - 0.75
   * - forward
     - 10000
     - 100
     - 58.1
     - 73.2
     - 0.79
