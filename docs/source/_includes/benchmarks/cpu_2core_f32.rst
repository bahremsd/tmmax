Intel(R) Xeon(R) Processor @ 2.30GHz, 2 cores; cpu: cpu; jax 0.12.0.1, tmmax 1.2.0.dev0, single precision.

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
     - 0.039
     - 0.342
     - 8.8
     - 0.2
     - 6e-07
   * - 2
     - 20 x 20
     - 0.245
     - 0.613
     - 2.5
     - 0.5
     - 7e-07
   * - 2
     - 100 x 100
     - 2.17
     - 8.1
     - 3.7
     - 0.6
     - 1e-06
   * - 2
     - 100 x 1000
     - 20.8
     - 74.5
     - 3.6
     - 0.5
     - 1e-06
   * - 10
     - 1 x 200
     - 0.0779
     - 0.989
     - 12.7
     - 0.2
     - 2e-06
   * - 10
     - 20 x 20
     - 1.04
     - 1.63
     - 1.6
     - 0.7
     - 2e-06
   * - 10
     - 100 x 100
     - 11
     - 30.8
     - 2.8
     - 0.7
     - 2e-06
   * - 10
     - 100 x 1000
     - 136
     - 321
     - 2.4
     - 0.6
     - 3e-06
   * - 50
     - 1 x 200
     - 0.155
     - 3.02
     - 19.5
     - 0.2
     - 1e-05
   * - 50
     - 20 x 20
     - 0.768
     - 5.79
     - 7.5
     - 0.6
     - 1e-05
   * - 50
     - 100 x 100
     - 17
     - 118
     - 6.9
     - 0.6
     - 3e-05
   * - 50
     - 100 x 1000
     - 299
     - 1.15e+03
     - 3.9
     - 1.2
     - 3e-05
   * - 100
     - 1 x 200
     - 0.289
     - 5.19
     - 17.9
     - 0.2
     - 2e-05
   * - 100
     - 20 x 20
     - 1.34
     - 11.1
     - 8.3
     - 0.6
     - 5e-05
   * - 100
     - 100 x 100
     - 48.1
     - 219
     - 4.6
     - 0.6
     - 9e-05
   * - 100
     - 100 x 1000
     - 525
     - 2.16e+03
     - 4.1
     - 0.6
     - 9e-05
   * - 400
     - 1 x 200
     - 0.979
     - 20.3
     - 20.8
     - 0.4
     - 6e-05
   * - 400
     - 20 x 20
     - 4.82
     - 41.5
     - 8.6
     - 0.6
     - 8e-05
   * - 400
     - 100 x 100
     - 206
     - 891
     - 4.3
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
     - 0.198
     - 0.882
     - 0.16
     - 0.27
   * - 10
     - 0.588
     - 3.1
     - 0.63
     - 1.1
   * - 50
     - 1.1
     - 13.1
     - 3
     - 5.2
   * - 100
     - 1.99
     - 25.4
     - 6
     - 10
   * - 400
     - 8.07
     - 99
     - 24
     - 41

.. list-table::
   :header-rows: 1

   * - Task
     - Layers
     - Angles x wavelengths
     - Time (ms)
   * - tmm()
     - 10
     - 20 x 20
     - 2.42
   * - make_stack + spectrum
     - 10
     - 20 x 20
     - 1.88
   * - spectrum
     - 10
     - 20 x 20
     - 0.664
   * - spectrum, tabulated
     - 10
     - 20 x 20
     - 0.665
   * - incoherent substrate
     - 11
     - 1 x 200
     - 0.15
   * - absorption per layer
     - 10
     - 1 x 200
     - 0.189
   * - 5000 stacks with vmap
     - 10
     - 1 x 200
     - 166
   * - 5000 random designs
     - 12
     - 1 x 200
     - 2.02e+03
