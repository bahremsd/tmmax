Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz, 4 cores; cpu: cpu; jax 0.12.2, tmmax 1.2.0.dev0, single precision.

.. list-table::
   :header-rows: 1

   * - Layers
     - Angles x wavelengths
     - ``spectrum`` (ms)
     - kernel of 1.0 (ms)
     - Ratio
     - Compilation (s)
     - Largest error
   * - 2
     - 1 x 200
     - 0.0309
     - 0.43
     - 13.9
     - 0.3
     - 6e-07
   * - 2
     - 20 x 20
     - 0.349
     - 0.86
     - 2.5
     - 0.5
     - 7e-07
   * - 2
     - 100 x 100
     - 2.6
     - 11.7
     - 4.5
     - 0.6
     - 1e-06
   * - 2
     - 100 x 1000
     - 28.4
     - 111
     - 3.9
     - 0.6
     - 1e-06
   * - 10
     - 1 x 200
     - 0.101
     - 1.27
     - 12.6
     - 0.3
     - 2e-06
   * - 10
     - 20 x 20
     - 1.53
     - 2.58
     - 1.7
     - 0.5
     - 2e-06
   * - 10
     - 100 x 100
     - 12.7
     - 50.4
     - 4.0
     - 0.6
     - 2e-06
   * - 10
     - 100 x 1000
     - 152
     - 441
     - 2.9
     - 0.5
     - 2e-06
   * - 50
     - 1 x 200
     - 0.115
     - 5.12
     - 44.7
     - 0.6
     - 1e-05
   * - 50
     - 20 x 20
     - 0.887
     - 9.02
     - 10.2
     - 0.6
     - 1e-05
   * - 50
     - 100 x 100
     - 29.1
     - 190
     - 6.5
     - 0.6
     - 3e-05
   * - 50
     - 100 x 1000
     - 526
     - 1.68e+03
     - 3.2
     - 0.7
     - 3e-05
   * - 100
     - 1 x 200
     - 0.198
     - 9.51
     - 48.0
     - 0.4
     - 2e-05
   * - 100
     - 20 x 20
     - 1.59
     - 18.5
     - 11.7
     - 0.6
     - 5e-05
   * - 100
     - 100 x 100
     - 63.2
     - 398
     - 6.3
     - 0.6
     - 9e-05
   * - 100
     - 100 x 1000
     - 995
     - 3.33e+03
     - 3.4
     - 0.6
     - 1e-04
   * - 400
     - 1 x 200
     - 3.69
     - 33.9
     - 9.2
     - 0.6
     - 6e-05
   * - 400
     - 20 x 20
     - 6.18
     - 67.1
     - 10.9
     - 0.6
     - 9e-05
   * - 400
     - 100 x 100
     - 340
     - 1.57e+03
     - 4.6
     - 0.6
     - 1e-04

Gradient of the sum of R with respect to all thicknesses, 20 angles and 20 wavelengths:

.. list-table::
   :header-rows: 1

   * - Layers
     - ``spectrum`` (ms)
     - kernel of 1.0 (ms)
     - Memory (MB)
     - Memory of 1.0 (MB)
   * - 2
     - 0.354
     - 1.77
     - 0.16
     - 0.27
   * - 10
     - 1.81
     - 5.13
     - 0.63
     - 1.1
   * - 50
     - 1.4
     - 21.7
     - 3
     - 5.5
   * - 100
     - 2.83
     - 40.6
     - 6
     - 11
   * - 400
     - 11.8
     - 181
     - 25
     - 44

.. list-table::
   :header-rows: 1

   * - Task
     - Layers
     - Angles x wavelengths
     - Time (ms)
   * - tmm()
     - 10
     - 20 x 20
     - 11.3
   * - make_stack + spectrum
     - 10
     - 20 x 20
     - 27.4
   * - spectrum
     - 10
     - 20 x 20
     - 2.77
   * - spectrum, tabulated
     - 10
     - 20 x 20
     - 2.54
   * - incoherent substrate
     - 11
     - 1 x 200
     - 0.166
   * - absorption per layer
     - 10
     - 1 x 200
     - 0.232
   * - 5000 stacks with vmap
     - 10
     - 1 x 200
     - 147
   * - 5000 random designs
     - 12
     - 1 x 200
     - 1.99e+03
