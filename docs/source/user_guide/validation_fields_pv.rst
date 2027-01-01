Validation of fields and photocurrents
======================================

Absorption per layer, field profiles and currents are easy to get almost right. These tests compare them with Byrnes ``tmm`` 0.2.0, which runs next to tmmax in
the test suite, with closed forms and with energy conservation.

.. list-table::
   :header-rows: 1
   :widths: 46 20 34

   * - What is compared
     - Agreement
     - Test
   * - absorption of every layer, R and T; random metals and dielectrics, s and p, 0 to 80 degrees
     - 1e-12 (x64), 1e-5 (float32)
     - ``tests/fields/test_absorption.py::test_coherent_vs_byrnes``
   * - the same for stacks with thick absorbing layers
     - 1e-12 (x64), 2e-5 (float32)
     - ``tests/fields/test_absorption.py::test_incoherent_patterns_vs_byrnes``
   * - a thick glass against the average of coherent results
     - 2e-6
     - ``tests/fields/test_absorption.py::test_phase_average_of_a_coherent_glass``
   * - very weak absorption in single precision
     - relative 1e-4
     - ``tests/fields/test_absorption.py::test_weak_absorption_keeps_relative_precision_in_float32``
   * - complex fields, power flow and local absorption at every depth
     - 1e-12 (x64), 1e-5 (float32)
     - ``tests/fields/test_profile.py::test_vs_byrnes_position_resolved``
   * - the power flow is continuous, and its slope is the local absorption
     - 1e-12 at interfaces, 1e-3 for the numerical slope
     - ``tests/fields/test_profile.py::test_continuity_and_energy``
   * - formula for the local absorption and its integral
     - relative 1e-10 (x64)
     - ``tests/fields/test_analytic.py::test_pointwise_and_integral_vs_byrnes``
   * - peak of the field in every layer
     - relative 1e-6 (x64)
     - ``tests/fields/test_lidt.py::test_peaks_vs_dense_sampling``
   * - standing wave in a quarter-wave mirror
     - 3 %, the limit of a long mirror
     - ``tests/fields/test_lidt.py::test_quarter_wave_mirror``
   * - current of a perfect absorber from the photon flux of AM1.5G
     - relative 3e-4, the grid of the example
     - ``tests/pv/test_photocurrent.py::test_box_absorber_and_reference_limit``
   * - reflection, transmission, parasitic and useful absorption add up to all photons
     - 1e-12 (x64), 5e-6 (float32)
     - ``tests/pv/test_photocurrent.py::test_loss_breakdown_closes``
   * - current from the generation rate against current from the absorption
     - relative 1e-8 (x64)
     - ``tests/pv/test_generation.py::test_depth_integral_equals_jsc``
   * - gradients against finite differences
     - relative 1e-5
     - ``tests/pv/test_photocurrent.py::test_gradient_of_jsc``

A new function for fields or solar cells brings a row for this table.
