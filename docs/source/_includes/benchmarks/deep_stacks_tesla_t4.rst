Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz, 4 cores; gpu: Tesla T4; jax 0.12.2, tmmax 1.2.0.dev0, single precision.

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
     - 0.808
     - 0.0996
     - 8.1
   * - gradient
     - 100
     - 1
     - 3.52
     - 0.465
     - 7.6
   * - forward
     - 100
     - 100
     - 0.891
     - 0.124
     - 7.2
   * - gradient
     - 100
     - 100
     - 4.16
     - 0.286
     - 15
   * - forward
     - 1000
     - 1
     - 7.51
     - 0.165
     - 45
   * - gradient
     - 1000
     - 1
     - 15.6
     - 0.469
     - 33
   * - forward
     - 1000
     - 100
     - 8.37
     - 0.265
     - 32
   * - gradient
     - 1000
     - 100
     - 17.6
     - 0.601
     - 29
   * - forward
     - 10000
     - 1
     - 56.4
     - 0.153
     - 370
   * - gradient
     - 10000
     - 1
     - 179
     - 0.554
     - 323
   * - forward
     - 10000
     - 100
     - 56.3
     - 3.26
     - 17
   * - gradient
     - 10000
     - 100
     - 203
     - 12.7
     - 16
