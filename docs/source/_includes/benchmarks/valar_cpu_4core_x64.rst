Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz, 4 cores; cpu: cpu; jax 0.12.2, tmmax 1.2.0.dev0, double precision.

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
     - 0.272
     - 0.51
     - 1.9
     - 0.5
     - 2e-15
   * - 2
     - 20 x 20
     - 0.372
     - 0.879
     - 2.4
     - 0.5
     - 2e-15
   * - 2
     - 100 x 100
     - 3.42
     - 13.8
     - 4.0
     - 0.5
     - 2e-15
   * - 2
     - 100 x 1000
     - 46.8
     - 139
     - 3.0
     - 0.5
     - 2e-15
   * - 10
     - 1 x 200
     - 1.05
     - 1.56
     - 1.5
     - 0.5
     - 4e-15
   * - 10
     - 20 x 20
     - 1.41
     - 3.31
     - 2.3
     - 0.5
     - 3e-15
   * - 10
     - 100 x 100
     - 12.4
     - 49.8
     - 4.0
     - 0.5
     - 4e-15
   * - 10
     - 100 x 1000
     - 192
     - 514
     - 2.7
     - 0.6
     - 5e-15
   * - 50
     - 1 x 200
     - 1.05
     - 5.72
     - 5.4
     - 0.6
     - 1e-14
   * - 50
     - 20 x 20
     - 1.49
     - 12
     - 8.1
     - 0.5
     - 2e-14
   * - 50
     - 100 x 100
     - 66.3
     - 220
     - 3.3
     - 0.6
     - 4e-14
   * - 50
     - 100 x 1000
     - 932
     - 2.04e+03
     - 2.2
     - 0.6
     - 6e-14
   * - 100
     - 1 x 200
     - 1.77
     - 11.3
     - 6.4
     - 0.5
     - 3e-14
   * - 100
     - 20 x 20
     - 2.46
     - 22
     - 9.0
     - 0.5
     - 7e-14
   * - 100
     - 100 x 100
     - 122
     - 433
     - 3.6
     - 0.6
     - 1e-13
   * - 100
     - 100 x 1000
     - 1.77e+03
     - 4.01e+03
     - 2.3
     - 0.6
     - 1e-13
   * - 400
     - 1 x 200
     - 7.32
     - 40.6
     - 5.5
     - 0.6
     - 7e-14
   * - 400
     - 20 x 20
     - 12
     - 83.3
     - 6.9
     - 0.6
     - 7e-14
   * - 400
     - 100 x 100
     - 659
     - 1.71e+03
     - 2.6
     - 0.6
     - 2e-13

Gradient of the sum of R with respect to all thicknesses, 20 angles and 20 wavelengths:

.. list-table::
   :header-rows: 1

   * - Layers
     - ``spectrum`` (ms)
     - kernel of 1.0 (ms)
     - Memory (MB)
     - Memory of 1.0 (MB)
   * - 2
     - 0.43
     - 1.81
     - 0.31
     - 0.52
   * - 10
     - 1.65
     - 5.83
     - 1.3
     - 2.2
   * - 50
     - 2.52
     - 24.5
     - 6
     - 11
   * - 100
     - 4.92
     - 47.1
     - 12
     - 22
   * - 400
     - 32.1
     - 204
     - 50
     - 86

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
     - 31.7
   * - spectrum
     - 10
     - 20 x 20
     - 1.53
   * - spectrum, tabulated
     - 10
     - 20 x 20
     - 1.43
   * - incoherent substrate
     - 11
     - 1 x 200
     - 0.634
   * - absorption per layer
     - 10
     - 1 x 200
     - 1.16
   * - 5000 stacks with vmap
     - 10
     - 1 x 200
     - 381
   * - 5000 random designs
     - 12
     - 1 x 200
     - 2.54e+03
