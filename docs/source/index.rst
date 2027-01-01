.. role:: tmmgreen

:tmmgreen:`TMMax`: High-performance modeling of multilayer thin-film structures using transfer matrix method with JAX
=====================================================================================================================

.. image:: _static/logo_tmmax.png
   :width: 100%
   :align: center

Optical multilayer thin films are essential building blocks in modern photonic systems, enabling precise control over reflectance, transmittance, and phase response. **Fast** and **reliable** simulation of these structures is critical for the design and analysis of advanced coatings such as distributed Bragg reflectors, anti-reflection layers, and spectral filters.

Traditional implementations of the transfer matrix method remain widely used for simulating these structures. However, their scalar treatment of wavelength and angle of incidence often leads to redundant recalculations, resulting in inefficiencies for large-scale simulations. In addition, conventional approaches lack native support for automatic differentiation, limiting their utility in gradient-based inverse design. To address these challenges, we introduce :tmmgreen:`TMMax`, a Python library that fully vectorizes and accelerates the transfer matrix method using the high-performance machine learning framework `JAX <https://docs.jax.dev/en/latest/index.html>`_. Designed as a versatile and extensible tool for thin-film optics research, :tmmgreen:`TMMax` integrates a suite of advanced numerical techniques and leverages just-in-time (JIT) compilation for optimal performance.

Originally developed with CPU-based execution to ensure broad accessibility, :tmmgreen:`TMMax` seamlessly scales to GPU and TPU platforms through JAX’s unified execution model. This ensures that users can benefit from both flexibility and computational efficiency, regardless of their available hardware.

:tmmgreen:`TMMax` also provides a curated material database with 71 data sets for commonly used thin-film materials. Most refractive index and extinction coefficient datasets are sourced from `refractiveindex.info <https://refractiveindex.info/>`_, which compiles values from peer-reviewed literature. The database is fully extensible, and contributions from the community are encouraged. Researchers can easily add new materials by submitting issues or pull requests, supporting collaborative growth of the resource.

Beyond forward simulation, :tmmgreen:`TMMax` natively supports automatic differentiation via JAX’s autograd functionality. This enables analytical gradient calculations of optical properties with respect to arbitrary system parameters. Such capabilities open the door to gradient-based inverse design, optimization workflows assisted by machine learning, and parameter estimation tasks in photonics, thereby establishing :tmmgreen:`TMMax` as a powerful enabler for next-generation thin-film engineering.

Benchmarking demonstrates that :tmmgreen:`TMMax` is capable of simulating thin-film stacks containing hundreds of layers within seconds. Compared to baseline NumPy implementations, :tmmgreen:`TMMax` achieves speedups of several hundred times, providing a substantial advantage in computational throughput. This scalability empowers researchers to efficiently design and optimize large and complex multilayer structures, significantly accelerating the research and development cycle.

.. raw:: html

   <h2>Contents</h2>

   <style>
   .tooltip {
       position: relative;
       display: inline-block;
       cursor: pointer;
       margin: 4px 0;
   }
   .tooltip .tooltiptext {
       visibility: hidden;
       width: 280px;
       background-color: #333;
       color: #fff;
       text-align: left;
       border-radius: 6px;
       padding: 6px;
       position: absolute;
       z-index: 1;
       left: 105%; /* show to the right of cursor */
       top: 50%;
       transform: translateY(-50%);
       opacity: 0;
       transition: opacity 0.3s;
   }
   .tooltip:hover .tooltiptext {
       visibility: visible;
       opacity: 1;
   }
   </style>

   <div class="tooltip"><a href="installation.html">Installation</a>
       <span class="tooltiptext">Environment setup and dependencies</span>
   </div><br>

   <div class="tooltip"><a href="quickstart.html">Quickstart</a>
       <span class="tooltiptext">First steps and essential commands</span>
   </div><br>

   <div class="tooltip"><a href="user_guide/index.html">User Guide</a>
       <span class="tooltiptext">Theoretical background, motivation, and numerical benchmark results</span>
   </div><br>

   <div class="tooltip"><a href="migration/index.html">Coming from another code</a>
       <span class="tooltiptext">Byrnes tmm, tmm_fast and PyMoosh in terms of TMMax</span>
   </div><br>

   <div class="tooltip"><a href="api/index.html">API reference</a>
       <span class="tooltiptext">Every function with its arguments</span>
   </div><br>

   <div class="tooltip"><a href="examples/index.html">Examples</a>
       <span class="tooltiptext">Demonstration cases for practical use</span>
   </div><br>

   <div class="tooltip"><a href="tmmax_workshops/index.html">Workshops</a>
       <span class="tooltiptext">Instructional sessions designed to teach users how to work with TMMax</span>
   </div><br>

   <div class="tooltip"><a href="contributing.html">Contributing</a>
       <span class="tooltiptext">Community guidelines for participation</span>
   </div><br>

   <div class="tooltip"><a href="credits.html">Credits</a>
       <span class="tooltiptext">References to external projects and resources that inspired this work</span>
   </div><br>

   <div class="tooltip"><a href="faq.html">FAQ</a>
       <span class="tooltiptext">Frequently asked questions</span>
   </div><br>

.. toctree::
   :hidden:

   installation
   quickstart
   user_guide/index
   migration/index
   api/index
   known_issues
   policy
   api_stability
   examples/index
   pv/index
   tmmax_workshops/index
   contributing
   dev/numerical_contract
   dev/extension_contract
   dev/legacy_map
   dev/core_gate
   credits
   faq

Citing :tmmgreen:`TMMax`
========================

If you find the :tmmgreen:`TMMax` library useful in your work, we kindly ask that you consider citing it.  

The software paper is published in the **Journal of Open Source Software (JOSS)**, DOI `10.21105/joss.09088 <https://doi.org/10.21105/joss.09088>`_.

Here is the recommended citation in BibTeX format:

.. code-block:: latex

   @article{tmmax,
         doi = {10.21105/joss.09088},
         url = {https://doi.org/10.21105/joss.09088},
         year = {2025}, publisher = {The Open Journal},
         volume = {10}, number = {114}, pages = {9088},
         author = {Danis, Bahrem Serhat and Zayim, Esra},
         title = {TMMax: High-performance modeling of multilayer thin-film structures using transfer matrix method with JAX},
         journal = {Journal of Open Source Software}
   }

License
==========


This project is licensed under the  `MIT License <https://opensource.org/license/MIT>`_, which permits free use, modification, and distribution of the software, provided that the original copyright notice and license terms are included in all copies or substantial portions of the software. For a detailed explanation of the terms and conditions, please refer to the `LICENSE <https://github.com/bahremsd/tmmax/blob/master/LICENSE>`_ file.


Acknowledgements
================

This work was supported by the Scientific and Technological Research Council of Türkiye (TUBITAK) under the 2209-A Research Project Support Programme for Undergraduate Students, 2022 First-Term Call.