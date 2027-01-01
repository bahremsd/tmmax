Feature Status
==============

This page lists what the code in this repository does.

- **Stable**: covered by the :doc:`compatibility policy <../policy>`. Names, arguments and default results stay.
- **New**: tested and documented, new in version 2.0.0. The same policy holds for them from this release on.
- **Experimental**: tested, but names and arguments may change in any release.

The package on PyPI can be older than this page. ``tmmax.show_versions()`` prints the version that you have, and the
`changelog <https://github.com/bahremsd/tmmax/blob/master/CHANGELOG.md>`_ says what each release contains.

.. list-table::
   :header-rows: 1
   :widths: 44 12 30 14

   * - Feature
     - Status
     - Where
     - Guide
   * - Coherent and incoherent stacks, s and p polarization
     - Stable
     - ``tmmax.tmm.tmm``
     - :doc:`legacy_tmm`
   * - Built-in n and k tables and adding your own
     - Stable
     - ``tmmax.data``, ``tmmax.materials``, ``tmmax.io``
     - :doc:`materials`
   * - Thickness sensitivity
     - Stable
     - ``tmmax.analysis.thickness_sensitivity``
     - :doc:`legacy_tmm`
   * - Double precision (#48)
     - Stable
     - ``JAX_ENABLE_X64=1``
     - :doc:`accuracy`
   * - Stacks as objects, one call for R, T, A, r and t, all polarizations
     - New
     - ``tmmax.make_stack``, ``tmmax.spectrum``
     - :doc:`new_api`
   * - Coherent, incoherent and partly coherent layers in one stack (#42)
     - New
     - ``tmmax.spectrum``, ``tmmax.measurement``
     - :doc:`new_api`
   * - Dispersion models, mixtures, temperature (#14), Kramers-Kronig checks
     - New
     - ``tmmax.materials``
     - :doc:`materials`
   * - refractiveindex.info pages (#41)
     - New
     - ``tmmax.io.load_rii``
     - :doc:`materials`
   * - Rough, graded and atomically thin layers
     - New
     - ``tmmax.roughness``, ``tmmax.interlayers``, ``tmmax.profiles``, ``tmmax.sheets``
     - :doc:`advanced_layers`
   * - Fields and absorption per layer (#5, #7)
     - New
     - ``tmmax.fields``
     - :doc:`fields`
   * - Solar cells and photodetectors (#46)
     - New
     - ``tmmax.pv``
     - :doc:`pv`
   * - Cones, bandwidth, polarization and instruments (#8)
     - New
     - ``tmmax.measurement``
     - :doc:`measurement`
   * - Ellipsometry and Mueller matrices (#3)
     - New
     - ``tmmax.ellipsometry``
     - :doc:`ellipsometry`
   * - Fits of thickness, n and k with uncertainties (#50)
     - New
     - ``tmmax.fit``, ``tmmax.optim``
     - :doc:`fitting`
   * - Phase, group delay and dispersion (#17)
     - New
     - ``tmmax.ultrafast``
     - :doc:`ultrafast`
   * - Design: refinement, needle synthesis, robust designs, classic formulas
     - New
     - ``tmmax.design``
     - :doc:`design`
   * - Production errors, monitoring, yield and uniformity (#18)
     - New
     - ``tmmax.manufacturing``
     - :doc:`manufacturing`
   * - Colour, colour differences and charts (#2, #4, #13)
     - New
     - ``tmmax.color``
     - :doc:`color`
   * - Thermal emission, radiative cooling, thermophotovoltaics
     - New
     - ``tmmax.thermal``
     - :doc:`thermal`
   * - Surface plasmon sensors
     - New
     - ``tmmax.plasmonics``
     - :doc:`plasmonics`
   * - Batches of stacks, compilation cache, several devices
     - New
     - ``tmmax.batch``, ``tmmax.perf``
     - :doc:`performance`
   * - Command line and stack files
     - New
     - ``tmmax run stack.yaml``
     - :doc:`command_line`
   * - Plots of spectra, fields, colours and tolerances
     - New
     - ``tmmax.plot``
     - :doc:`new_api`
   * - Anisotropic, magneto-optic, chiral and liquid-crystal layers, 4x4 (#11)
     - Experimental
     - ``tmmax.experimental.aniso``
     - :doc:`specialist`
   * - Guided and leaky modes, band gaps, surface states
     - Experimental
     - ``tmmax.experimental.modes``
     - :doc:`specialist`
   * - Gain and lasing threshold (#16)
     - Experimental
     - ``tmmax.experimental.active``
     - :doc:`specialist`
   * - Dipole emission and OLEDs
     - Experimental
     - ``tmmax.experimental.emission``
     - :doc:`specialist`
   * - X-ray and neutron reflectivity
     - Experimental
     - ``tmmax.experimental.xrr``
     - :doc:`specialist`
   * - Short pulses, prism and grating pairs
     - Experimental
     - ``tmmax.experimental.pulse``
     - :doc:`specialist`
   * - Near-field heat transfer
     - Experimental
     - ``tmmax.experimental.thermal``
     - :doc:`specialist`
   * - Glazing, colour rendering, broadband monitoring
     - Experimental
     - ``tmmax.experimental.glazing``, ``.color``, ``.manufacturing``
     - :doc:`specialist`

What tmmax does not do is on the :doc:`scope page <scope>`. Known problems are on the :doc:`known-issues page <../known_issues>`.
