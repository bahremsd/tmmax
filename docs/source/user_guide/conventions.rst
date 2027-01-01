Units and Conventions
=====================

This page fixes every unit, sign, shape and phase. Each statement has a number and a test of the same number in ``tests/test_conventions.py``, so the page and
the code cannot drift apart. "Legacy" means the functions of version 1.0 (``tmmax.tmm.tmm`` and its relatives); "new API" means ``make_stack`` and
``spectrum``. The equations are in :doc:`theory`.

In short: metres, radians, :math:`N = n + ik` with :math:`k > 0` for loss, :math:`e^{-i\omega t}`, results ``(n_angles, n_wavelengths)``.

Units, shapes and types
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 8 62 30

   * - Number
     - Statement
     - Test
   * - C01
     - Lengths are in metres, angles in radians. Only the ratio of thickness and wavelength matters. Table files hold micrometres and are converted when read.
     - ``test_C01_units_are_metres_and_radians``
   * - C02
     - Results have the shape ``(n_angles, n_wavelengths)``. The default type is ``float32`` and ``complex64``; with ``jax_enable_x64`` it is double precision.
     - ``test_C02_shape_and_dtype``
   * - C03
     - A stack of ``N`` layers has ``N + 2`` media, from the side of the light to the exit side, and ``N`` thicknesses. Layers are counted from 0.
     - ``test_C03_list_lengths``
   * - C11
     - Angles and wavelengths form a grid. ``paired=True`` of the new API combines them one by one and returns ``(n,)``.
     - ``test_C11_grid_and_paired_layout``
   * - C12
     - Outside its table a material keeps the value of the nearest end (see below).
     - ``test_C12_tables_are_clamped``

Waves
-----

.. list-table::
   :header-rows: 1
   :widths: 8 62 30

   * - Number
     - Statement
     - Test
   * - C04
     - Fields go as :math:`e^{i(kz - \omega t)}`. The index is :math:`N = n + ik`; :math:`k > 0` is loss. The phase of ``t`` grows with the thickness.
     - ``test_C04_time_factor_and_loss``
   * - C05
     - ``r`` and ``t`` are ratios of electric fields. At normal incidence :math:`r_p = -r_s` and :math:`t_p = t_s`. ``r_p`` of a bare surface changes its sign at
       Brewster's angle.
     - ``test_C05_sign_of_r_p``
   * - C06
     - The phase of ``r`` refers to the first interface, that of ``t`` to the last one on the exit side and the first one on the incidence side.
     - ``test_C06_phase_references``
   * - C07
     - The in-plane wavevector :math:`\xi = k_x / k_0 = n_0 \sin\theta_0` is the same in all media. :math:`q = \sqrt{N^2 - \xi^2}` takes the root with
       :math:`\mathrm{Im}\, q > 0`, and for real :math:`q` the one with :math:`\mathrm{Re}\, q > 0`.
     - ``test_C07_branch_of_the_normal_wavevector``
   * - C08
     - Results are continuous when a loss goes to zero and when the angle passes the critical angle.
     - ``test_C08_continuity``
   * - C16
     - The legacy functions treat :math:`|\mathrm{Im}(N\cos\theta)|` below :math:`1000 \cdot 2.2\times10^{-16}` as zero when they pick the forward wave; the new
       core uses a threshold relative to :math:`q` and to the precision of the type.
     - ``test_C16_threshold_for_evanescent_waves``

Powers
------

.. list-table::
   :header-rows: 1
   :widths: 8 62 30

   * - Number
     - Statement
     - Test
   * - C09
     - ``T`` is the power that crosses the last interface, :math:`|t|^2\,\mathrm{Re}(N_f \cos\theta_f) / \mathrm{Re}(N_0 \cos\theta_0)` for s light and
       with :math:`\mathrm{Re}(N \overline{\cos\theta})` for p light. In an absorbing exit medium it is the value right behind the interface.
     - ``test_C09_transmittance_into_an_absorbing_medium``
   * - C10
     - An incoherent layer adds powers, not fields: its thickness changes ``R`` and ``T`` only through absorption. In ``coherency_list`` of the legacy
       functions ``1`` marks an **incoherent** layer; in ``make_stack`` it is ``incoherent=True``.
     - ``test_C10_incoherent_layers``
   * - C15
     - ``A = 1 - R - T``. In an absorbing incidence medium incoming and reflected light do not add up independently, and the sum needs the cross term of
       ``tmmax.core.coherent.cross_term``.
     - ``test_C15_absorptance``

Numbers
-------

.. list-table::
   :header-rows: 1
   :widths: 8 62 30

   * - Number
     - Statement
     - Test
   * - C13
     - For up to 10 layers the error of ``R`` and ``T`` against a double-precision reference stays below :math:`10^{-5}` in single and :math:`10^{-12}` in
       double precision. See :doc:`accuracy` for deep stacks.
     - ``test_C13_accuracy``
   * - C14
     - The new core returns finite numbers for every finite input, also for thick metals where the transfer matrix of the legacy path overflows.
     - ``test_C14_no_overflow``

Two methods exist. The legacy path multiplies 2x2 transfer matrices. The new core (and ``tmm(..., method="stable")``) combines the interfaces one after the
other with the star product of their scattering matrices, which never forms growing exponentials.

Other conventions live next to their topic: :math:`\Psi` and :math:`\Delta` in :doc:`ellipsometry`, group delay in :doc:`ultrafast`, tensors and circular
polarization in :doc:`specialist`, colour in :doc:`color`.

Conversion to other codes
-------------------------

.. list-table::
   :header-rows: 1

   * - Code
     - Time factor, loss
     - :math:`r_p` at 0 degrees
     - Lengths, angles
     - Checked by
   * - tmmax
     - :math:`e^{-i\omega t}`, :math:`n + ik`
     - :math:`-r_s`
     - m, rad
     - ``tests/test_conventions.py``
   * - Byrnes ``tmm`` 0.2.0
     - :math:`e^{-i\omega t}`, :math:`n + ik`
     - :math:`-r_s`
     - any unit, rad; ``c_list`` uses ``'i'`` and ``'c'``
     - ``tests/core``, ``tests/compat``
   * - PyMoosh 4
     - :math:`e^{-i\omega t}`; takes permittivities
     - :math:`-r_s`; its ``t_p`` compares magnetic fields and is larger by :math:`N_f / N_0`
     - nm, rad
     - ``tests/test_migration.py``
   * - pyElli
     - :math:`e^{-i\omega t}`, :math:`n + ik`
     - :math:`-r_s`
     - nm, degrees
     - ``tests/ellipsometry/test_pyelli_adapter.py``
   * - tmm_fast 0.3
     - :math:`e^{-i\omega t}`, :math:`n + ik`
     - :math:`-r_s` (from its documentation)
     - m, rad; first and last thickness ``inf``
     - not run
   * - X-ray programs (refnx, GenX)
     - scattering length density instead of an index
     - only s
     - angstrom, :math:`q` instead of an angle
     - ``tests/experimental/test_xrr.py``

Out-of-range wavelengths
------------------------

Every material table covers a finite wavelength interval. A wavelength outside it is
clamped to the nearest table end (the historical behaviour). ``tmm()`` makes that visible
with the keyword-only ``out_of_range=``:

- ``None`` (default): same numbers as before, plus one ``UserWarning`` per material and
  calling line. Passing ``-W error`` turns the warning into an exception.
- ``"clamp"``: silent clamping; numbers are bit-identical to the default.
- ``"error"``: ``ValueError`` before any computation, naming the material, its table
  range and the offending wavelengths in metres and micrometres.
- ``"nan"``: the outside wavelength columns of both ``R`` and ``T`` are ``NaN``; the
  inside columns are unchanged.

A wavelength exactly at a table end is inside. The bundled ``Si`` table covers 2-20 µm,
so a visible call is out of range::

    from tmmax.tmm import tmm

    tmm(["Air", "Si", "Air"], [100e-9], [500e-9], [0.0])
    # UserWarning: Wavelength outside the data range of 'Si' (2-20 um): ...

    tmm(["Air", "Si", "Air"], [100e-9], [500e-9], [0.0], out_of_range="error")
    # ValueError: Wavelength outside the data range of 'Si' (2-20 um): requested ...

``interpolate_nk()`` is the low-level helper and is different: its default
``out_of_range="linear"`` extrapolates linearly (for example ``k = -6.24e-8`` for ``Si`` at
500 nm, a small gain). Pass ``out_of_range="clamp"`` for the table-end values used by
``tmm()``, or ``"nan"`` to mark outside points. In the new API the rule belongs to the material: ``tmmax.materials.from_arrays(..., extrapolation="nan")``.

