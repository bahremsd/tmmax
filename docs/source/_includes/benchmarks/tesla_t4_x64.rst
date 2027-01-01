Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz, 4 cores; gpu: Tesla T4; jax 0.12.2, tmmax 1.2.0.dev0, double precision.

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
     - 0.243
     - 1.42
     - 5.8
     - 0.5
     - 1e-15
   * - 2
     - 20 x 20
     - 0.242
     - 1.26
     - 5.2
     - 0.4
     - 2e-15
   * - 2
     - 100 x 100
     - 0.65
     - 3.44
     - 5.3
     - 0.5
     - 2e-15
   * - 2
     - 100 x 1000
     - 5.34
     - 11.2
     - 2.1
     - 0.8
     - 3e-15
   * - 10
     - 1 x 200
     - 0.425
     - 3.61
     - 8.5
     - 0.5
     - 4e-15
   * - 10
     - 20 x 20
     - 0.421
     - 3.55
     - 8.4
     - 0.4
     - 4e-15
   * - 10
     - 100 x 100
     - 1.08
     - 10.7
     - 10.0
     - 0.7
     - 4e-15
   * - 10
     - 100 x 1000
     - 12.5
     - 36
     - 2.9
     - 1.0
     - 5e-15
   * - 50
     - 1 x 200
     - 1.35
     - 14.6
     - 10.8
     - 0.5
     - 2e-14
   * - 50
     - 20 x 20
     - 1.79
     - 12.7
     - 7.1
     - 0.5
     - 2e-14
   * - 50
     - 100 x 100
     - 5.22
     - 22.7
     - 4.3
     - 0.8
     - 4e-14
   * - 50
     - 100 x 1000
     - 51.1
     - 169
     - 3.3
     - 0.9
     - 6e-14
   * - 100
     - 1 x 200
     - 1.21
     - 17.5
     - 14.5
     - 0.5
     - 4e-14
   * - 100
     - 20 x 20
     - 3.25
     - 18
     - 5.5
     - 0.5
     - 6e-14
   * - 100
     - 100 x 100
     - 9.92
     - 44.2
     - 4.5
     - 0.7
     - 1e-13
   * - 100
     - 100 x 1000
     - 102
     - 335
     - 3.3
     - 0.7
     - 1e-13
   * - 400
     - 1 x 200
     - 10.7
     - 66.9
     - 6.2
     - 0.7
     - 9e-14
   * - 400
     - 20 x 20
     - 12
     - 68.6
     - 5.7
     - 0.9
     - 1e-13
   * - 400
     - 100 x 100
     - 39.8
     - 174
     - 4.4
     - 0.8
     - 2e-13
   * - 400
     - 100 x 1000
     - 402
     - 1.29e+03
     - 3.2
     - 0.8
     - 3e-13

Gradient of the sum of R with respect to all thicknesses, 20 angles and 20 wavelengths:

.. list-table::
   :header-rows: 1

   * - Layers
     - ``spectrum`` (ms)
     - kernel of 1.0 (ms)
     - Memory (MB)
     - Memory of 1.0 (MB)
   * - 2
     - 0.342
     - 2.92
     - 0.22
     - 4.6
   * - 10
     - 0.923
     - 10.9
     - 0.94
     - 5.9
   * - 50
     - 4.24
     - 23.5
     - 4.2
     - 12
   * - 100
     - 8.12
     - 45.3
     - 8.4
     - 19
   * - 400
     - 19.6
     - 189
     - 33
     - 68

.. list-table::
   :header-rows: 1

   * - Task
     - Layers
     - Angles x wavelengths
     - Time (ms)
   * - tmm()
     - 10
     - 20 x 20
     - 14.4
   * - make_stack + spectrum
     - 10
     - 20 x 20
     - 30.1
   * - spectrum
     - 10
     - 20 x 20
     - 1.14
   * - spectrum, tabulated
     - 10
     - 20 x 20
     - 0.483
   * - incoherent substrate
     - 11
     - 1 x 200
     - 0.535
   * - absorption per layer
     - 10
     - 1 x 200
     - 0.792
   * - 5000 stacks with vmap
     - 10
     - 1 x 200
     - 19.9
   * - 5000 random designs
     - 12
     - 1 x 200
     - 139
