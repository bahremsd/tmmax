Intel(R) Xeon(R) Processor @ 2.30GHz, 2 cores; cpu: cpu; jax 0.12.0.1, tmmax 1.2.0.dev0, double precision.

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
     - 0.0433
     - 0.293
     - 6.8
     - 0.2
     - 2e-15
   * - 2
     - 20 x 20
     - 0.232
     - 0.653
     - 2.8
     - 0.5
     - 1e-15
   * - 2
     - 100 x 100
     - 2.7
     - 9.02
     - 3.3
     - 0.5
     - 2e-15
   * - 2
     - 100 x 1000
     - 26.7
     - 86
     - 3.2
     - 0.5
     - 2e-15
   * - 10
     - 1 x 200
     - 0.088
     - 0.971
     - 11.0
     - 0.2
     - 4e-15
   * - 10
     - 20 x 20
     - 0.778
     - 2.14
     - 2.8
     - 0.5
     - 3e-15
   * - 10
     - 100 x 100
     - 19.7
     - 33.4
     - 1.7
     - 0.5
     - 5e-15
   * - 10
     - 100 x 1000
     - 157
     - 364
     - 2.3
     - 0.5
     - 5e-15
   * - 50
     - 1 x 200
     - 0.279
     - 3.25
     - 11.6
     - 0.2
     - 1e-14
   * - 50
     - 20 x 20
     - 1.29
     - 6.79
     - 5.2
     - 0.5
     - 2e-14
   * - 50
     - 100 x 100
     - 43.9
     - 135
     - 3.1
     - 0.5
     - 4e-14
   * - 50
     - 100 x 1000
     - 533
     - 1.48e+03
     - 2.8
     - 0.5
     - 5e-14
   * - 100
     - 1 x 200
     - 0.455
     - 6.38
     - 14.0
     - 0.2
     - 3e-14
   * - 100
     - 20 x 20
     - 2.48
     - 13.8
     - 5.6
     - 0.6
     - 7e-14
   * - 100
     - 100 x 100
     - 93
     - 297
     - 3.2
     - 0.5
     - 1e-13
   * - 100
     - 100 x 1000
     - 1.08e+03
     - 2.92e+03
     - 2.7
     - 0.6
     - 1e-13
   * - 400
     - 1 x 200
     - 1.58
     - 23.9
     - 15.1
     - 0.4
     - 7e-14
   * - 400
     - 20 x 20
     - 9.2
     - 56.4
     - 6.1
     - 0.5
     - 7e-14
   * - 400
     - 100 x 100
     - 409
     - 1.18e+03
     - 2.9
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
     - 0.278
     - 1.01
     - 0.31
     - 0.54
   * - 10
     - 1.01
     - 3.6
     - 1.3
     - 2.1
   * - 50
     - 1.69
     - 14.1
     - 6
     - 10
   * - 100
     - 3.32
     - 30.5
     - 12
     - 20
   * - 400
     - 13.3
     - 128
     - 48
     - 81

.. list-table::
   :header-rows: 1

   * - Task
     - Layers
     - Angles x wavelengths
     - Time (ms)
   * - tmm()
     - 10
     - 20 x 20
     - 2.8
   * - make_stack + spectrum
     - 10
     - 20 x 20
     - 2.06
   * - spectrum
     - 10
     - 20 x 20
     - 0.986
   * - spectrum, tabulated
     - 10
     - 20 x 20
     - 0.971
   * - incoherent substrate
     - 11
     - 1 x 200
     - 0.137
   * - absorption per layer
     - 10
     - 1 x 200
     - 0.187
   * - 5000 stacks with vmap
     - 10
     - 1 x 200
     - 261
   * - 5000 random designs
     - 12
     - 1 x 200
     - 2.38e+03
