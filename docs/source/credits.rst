.. role:: tmmgreen

Credits
=======

The development of the :tmmgreen:`TMMax` library has been influenced and supported by a number of exceptional tools, libraries, and publications in the field of optical multilayer thin films. We would like to acknowledge these contributions and provide references for further exploration.

Third-party libraries
---------------------

Some approaches are inspired by the `tmm <https://github.com/sbyrnes321/tmm>`_ library of Steven Byrnes. We sincerely thank Dr. Byrnes for this comprehensive
and widely used resource. Other implementations of the method:

- `vtmm <https://github.com/fancompute/vtmm>`_: TensorFlow, for GPUs.
- `tmm-fast <https://github.com/MLResearchAtOSRAM/tmm_fast>`_: PyTorch, batches of stacks on CPU and GPU.
- `PyMoosh <https://github.com/AnMoreau/PyMoosh>`_: NumPy, with beams and design tools.

:doc:`migration/index` translates between them and :tmmgreen:`TMMax`.

Data and standards
------------------

- refractive indices: `refractiveindex.info <https://refractiveindex.info/>`_ (CC0) and the papers named by ``tmmax.io.describe``;
- solar spectrum: ASTM G173-03 reference spectrum AM1.5;
- colour: observers, illuminants and formulas of the CIE.

Key publications
----------------

- C. C. Katsidis and D. I. Siapkas, "General transfer-matrix method for optical multilayer systems with coherent, partially coherent, and incoherent
  interference", *Applied Optics* 41, 3978 (2002), `doi:10.1364/AO.41.003978 <https://doi.org/10.1364/AO.41.003978>`_: incoherent layers.
- S. J. Byrnes, "Multilayer optical calculations", `arXiv:1603.02720 <https://arxiv.org/abs/1603.02720>`_: coherent stacks, absorption and signs.

Citing :tmmgreen:`TMMax`
------------------------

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
