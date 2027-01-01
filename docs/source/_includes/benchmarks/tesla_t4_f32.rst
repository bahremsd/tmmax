Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz, 4 cores; gpu: Tesla T4; jax 0.12.2, tmmax 1.2.0.dev0, single precision.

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
     - 0.135
     - 0.885
     - 6.6
     - 0.4
     - 8e-07
   * - 2
     - 20 x 20
     - 0.15
     - 0.934
     - 6.2
     - 0.4
     - 1e-06
   * - 2
     - 100 x 100
     - 0.142
     - 2.66
     - 18.8
     - 0.4
     - 1e-06
   * - 2
     - 100 x 1000
     - 0.547
     - 9.84
     - 18.0
     - 0.6
     - 1e-06
   * - 10
     - 1 x 200
     - 0.197
     - 2.62
     - 13.3
     - 0.3
     - 2e-06
   * - 10
     - 20 x 20
     - 0.232
     - 2.71
     - 11.7
     - 0.4
     - 2e-06
   * - 10
     - 100 x 100
     - 0.283
     - 8.69
     - 30.7
     - 0.6
     - 3e-06
   * - 10
     - 100 x 1000
     - 3.32
     - 28.7
     - 8.6
     - 0.7
     - 3e-06
   * - 50
     - 1 x 200
     - 0.525
     - 10.8
     - 20.5
     - 0.4
     - 1e-05
   * - 50
     - 20 x 20
     - 0.543
     - 11.1
     - 20.5
     - 0.5
     - 2e-05
   * - 50
     - 100 x 100
     - 1.83
     - 19.3
     - 10.5
     - 0.7
     - 4e-05
   * - 50
     - 100 x 1000
     - 17.1
     - 131
     - 7.7
     - 0.8
     - 4e-05
   * - 100
     - 1 x 200
     - 0.694
     - 16.1
     - 23.2
     - 0.3
     - 3e-05
   * - 100
     - 20 x 20
     - 0.965
     - 18.6
     - 19.2
     - 0.5
     - 5e-05
   * - 100
     - 100 x 100
     - 3.56
     - 36
     - 10.1
     - 0.6
     - 9e-05
   * - 100
     - 100 x 1000
     - 36.5
     - 261
     - 7.2
     - 0.7
     - 1e-04
   * - 400
     - 1 x 200
     - 3.31
     - 60.2
     - 18.2
     - 0.7
     - 1e-04
   * - 400
     - 20 x 20
     - 3.92
     - 59
     - 15.0
     - 0.7
     - 9e-05
   * - 400
     - 100 x 100
     - 14.8
     - 143
     - 9.7
     - 0.8
     - 1e-04
   * - 400
     - 100 x 1000
     - 140
     - 1.07e+03
     - 7.6
     - 0.7
     - 2e-04

Gradient of the sum of R with respect to all thicknesses, 20 angles and 20 wavelengths:

.. list-table::
   :header-rows: 1

   * - Layers
     - ``spectrum`` (ms)
     - kernel of 1.0 (ms)
     - Memory (MB)
     - Memory of 1.0 (MB)
   * - 2
     - 0.204
     - 1.37
     - 0.097
     - 4.5
   * - 10
     - 0.487
     - 4.2
     - 0.43
     - 5.1
   * - 50
     - 2.2
     - 17.6
     - 2.1
     - 8.5
   * - 100
     - 4.09
     - 21.8
     - 4.2
     - 13
   * - 400
     - 9.94
     - 84.4
     - 16
     - 38

.. list-table::
   :header-rows: 1

   * - Task
     - Layers
     - Angles x wavelengths
     - Time (ms)
   * - tmm()
     - 10
     - 20 x 20
     - 15
   * - make_stack + spectrum
     - 10
     - 20 x 20
     - 27.5
   * - spectrum
     - 10
     - 20 x 20
     - 0.867
   * - spectrum, tabulated
     - 10
     - 20 x 20
     - 0.237
   * - incoherent substrate
     - 11
     - 1 x 200
     - 0.166
   * - absorption per layer
     - 10
     - 1 x 200
     - 0.377
   * - 5000 stacks with vmap
     - 10
     - 1 x 200
     - 3.55
   * - 5000 random designs
     - 12
     - 1 x 200
     - 43.6
