.. role:: tmmgreen

Benchmarks
==========

Three numbers describe the speed of a JAX program: the time to import it, the time to **compile** it for a new shape, and the time to **run** it. A benchmark that
mixes them says little. ``benchmarks/suite.py`` measures compilation and run time apart, waits for every result, and compares it with a double-precision NumPy
reference; the error stands next to the time. :doc:`performance` explains how to use the results.
The tables name ``1.2.0.dev0``: that was the name of 2.0.0 during its development.

.. code-block:: bash

   python benchmarks/suite.py --out mine.json            # --x64 for double precision, --quick for a minute
   python benchmarks/bench_competitors.py --out other.json
   python benchmarks/table.py                            # rewrites the tables below from benchmarks/results

The new API against the kernel of version 1.0
---------------------------------------------

.. include:: ../_includes/benchmarks/cpu_2core_f32.rst

Double precision
----------------

.. include:: ../_includes/benchmarks/cpu_2core_x64.rst

A cluster node and a graphics card
----------------------------------

Four cores of a cluster node:

.. include:: ../_includes/benchmarks/valar_cpu_4core_f32.rst

.. include:: ../_includes/benchmarks/valar_cpu_4core_x64.rst

A Tesla T4. Its data sheet gives double precision 1/32 of the speed of single precision; these programs become about three times slower.

.. include:: ../_includes/benchmarks/tesla_t4_f32.rst

.. include:: ../_includes/benchmarks/tesla_t4_x64.rst

Very deep stacks
----------------

``spectrum(..., combine="associative")`` joins the layers in pairs. A graphics card gains much, a processor nothing; see :doc:`performance`.

.. include:: ../_includes/benchmarks/deep_stacks_tesla_t4.rst

.. include:: ../_includes/benchmarks/deep_stacks_valar_4core.rst

Other programs
--------------

One thread, double precision, the same stack for all. ``tmm`` is the reference implementation of Byrnes; it computes one point at a time and more quantities than R.

.. include:: ../_includes/benchmarks/competitors_cpu_1core.rst

One core of the cluster node, and the Tesla T4 next to one core for ``tmm``:

.. include:: ../_includes/benchmarks/competitors_valar_1core.rst

.. include:: ../_includes/benchmarks/competitors_tesla_t4.rst

The benchmark of the software paper
-----------------------------------

The figures below belong to version 1.0 and the paper in JOSS. Their times contain the compilation.

In multilayer optical thin-film simulations using the TMM, evaluating the runtime under different configurations and analyzing scalability are critical, as the parameters that most significantly affect runtime include the number of layers in the multilayer structure, the length of the wavelength array, and the length of the angle of incidence array. Each of these parameters can substantially increase the computational load. To benchmark the performance of the :tmmgreen:`TMMax` library, we used the tmm library developed by Steven Byrnes, which is implemented in Python using the NumPy, as the baseline. In all comparisons, both libraries receive identical inputs; that is, the same layer structure, material parameters, wavelength arrays, and angle arrays, ensuring a direct and fair performance comparison.

.. figure:: ../_static/layer_benchmark_figure.png
   :width: 90%
   :align: center

   Run time as a function of layer size, shown on a semi-logarithmic scale, comparing the tmm package (orange) with :tmmgreen:`TMMax` (blue). While the tmm runtime increases steeply with the number of layers, :tmmgreen:`TMMax` exhibits significantly improved scalability, with runtime growing slowly and eventually flattening for large stacks. The inset highlights that :tmmgreen:`TMMax` maintains a nearly constant execution time (1.0–1.2 s) for small layer counts (2, 22, 42). As the number of layers increases, the performance advantage of :tmmgreen:`TMMax` becomes more pronounced, reaching a speedup of approximately 18× at 2 layers and up to 700× at 400 layers.


To analyze the effect of increasing the number of layers on computational performance, we sample 20 different multilayer structures ranging from 2-layer to 400-layer. As the number of layers grows, the complexity of the multilayer structure correspondingly increases, impacting the computation time required for the simulation. The material of each layer is assigned by randomly picking from seven materials. The thickness of each individual layer was randomly selected within the range of 100 nm to 500 nm. The spectral domain was sampled with a wavelength array consisting of 20 uniformly spaced points spanning from 500 nm to 1000 nm, covering the visible to near-infrared region. Similarly, the angular domain was discretized with 20 evenly distributed incidence angles ranging from normal incidence (0 radians) up to grazing incidence (:math:`\pi`/2 radians). Throughout the study, these spectral and angular parameters were held constant to systematically analyze the impact of increasing the number of layers on the calculation of optical response. This approach enables a clear assessment of how structural complexity, via layer count, influences computational demand and optical characteristics independently of spectral or angular sampling variations. As shown in Figure 3, the runtime of the tmm increases rapidly as the number of layers increases, whereas :tmmgreen:`TMMax` increases much more slowly and exhibits a more scalable behavior. In the inset of Figure 3, the runtime of :tmmgreen:`TMMax` remains nearly constant (~1.0 to ~1.2 seconds) for low layer numbers (2, 22, 42). Additionally, as the number of layers increases, the speedup provided by :tmmgreen:`TMMax` increases. As can be seen in Figure 3, :tmmgreen:`TMMax` achieves approximately an 18-fold speedup for a 2-layer structure, while this acceleration reaches up to 700-fold for 400 layers.

.. figure:: ../_static/array_benchmark_figure.png
   :width: 100%
   :align: center

   The colormaps show the runtime performance of the tmm package and :tmmgreen:`TMMax` across varying simulation grid sizes, defined by the lengths of the wavelength and angle arrays. For an 8-layer stack (a), tmm's runtime increases significantly with grid size, while :tmmgreen:`TMMax` remains consistently faster; for small inputs, tmm shows a slight advantage over :tmmgreen:`TMMax`. A more pronounced performance gap appears in the 80-layer stack (b), where :tmmgreen:`TMMax` consistently completes simulations in under 8 seconds, while tmm exceeds 760 while tmm exceeds 760 seconds, highlighting the enhanced scalability and efficiency of :tmmgreen:`TMMax` in large-scale thin-film simulations.


Another important factor is the lengths of the wavelength and incident angle arrays. To benchmark the effects of these parameters, we perform tests analogous to the layer size benchmark configuration described above. However, this time, keeping the number of layers constant, we sample the sizes of the wavelength and angle arrays at 20 different values ranging from 2 to 100, and for each combination, we create simulation grids ranging from 2×2 to 100×100. In tests conducted for an 8-layer structure (Figure 4a), the runtime of the tmm increases rapidly as the grid size grows, reaching approximately 138 seconds for the 100×100 configuration. In contrast, :tmmgreen:`TMMax` exhibits resilience against this increase, remaining below 3 seconds across the entire grid. However, in the 2×2 grid of the two colormaps, we observe that tmm outperforms :tmmgreen:`TMMax`. This difference stems from the underlying implementations: tmm is implemented using NumPy, whereas :tmmgreen:`TMMax` is built upon JAX. Generally, NumPy achieves faster execution for small input sizes due to its minimal per-operation dispatch overhead, whereas JAX incurs a higher initialization cost that can adversely affect performance in such scenarios. This explains why the tmm code runs around 0.1 seconds and the :tmmgreen:`TMMax` code runs approximately 0.6 seconds. As shown in Figure 4b, the performance advantage of :tmmgreen:`TMMax` becomes significantly more evident when the number of layers reaches 80. While tmm’s runtime exceeds 760 seconds, :tmmgreen:`TMMax` remains below 8 seconds across the entire grid. This demonstrates that :tmmgreen:`TMMax` exhibits high efficiency and stability against both problem size and structural complexity.


To ensure the reliability of the comparisons, we use Python’s built-in timeit module. Each simulation repeats 50 times, and the average value is taken; thus, transient systematic effects minimize. The input parameters, including material sequences, layer thicknesses, wavelength values, and angle arrays, are kept the same for both libraries. The comparisons run on a single Intel Core i9 processor core only, without using any GPU or multicore processor, to ensure a fairer comparison.


