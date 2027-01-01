Data limits and advisories
==========================

Some bundled material tables are old, far-ultraviolet (FUV) oriented datasets
whose visible and near-infrared extinction coefficient ``k`` is much larger than
that of a modern low-loss coating film.  Others cover only the infrared.  The
tables are not changed: this page tells you which table is wrong for
which job and what to do instead.

The numbers below were measured from the installed tables with
``tmmax.data.load_nk_data_numpy`` and ``numpy.interp`` at 0.55 µm and 1.064 µm.
Every number in the table is recomputed from the installed tables by
``tests/test_material_advisories.py``, so a stale or invented value fails the
test suite.

Flags
-----

The machine-readable flags live in ``tmmax/nk_data/provenance.json``.  The four
names are frozen by this issue:

``k_overestimated_visible``
    ``k`` is far above a typical low-loss film at 400-1100 nm.
``ir_only``
    The table does not cover the visible.
``ends_before_1550nm``
    The table maximum is below 1.55 µm, so 1550 nm is clamped to the last row.
``fuv_oriented_table``
    The table starts near 0.03 µm; check visible/NIR ``k`` before coating work.

Materials and measured ranges
-----------------------------

.. csv-table:: Bundled tables, measured from the installed files
   :header: "Material", "Range (µm)", "Flags", "Problem", "k at 0.55 µm", "k at 1.064 µm", "What to do"
   :widths: 14, 16, 30, 30, 12, 12, 30

   "SiO2", "0.029971-1.510660", "k_overestimated_visible, ends_before_1550nm", "k is too high for low-loss coatings; table ends before 1550 nm (clamped)", "1.924069e-03", "9.783011e-04", "Use SiO2_sputter_Lemarchand2013 for a film, SiO2_Malitson1965 for fused silica, or a constant index"
   "Ta2O5", "0.029494-1.514290", "k_overestimated_visible, ends_before_1550nm", "k is too high for low-loss coatings; table ends before 1550 nm (clamped)", "1.093152e-02", "1.693864e-03", "Use Ta2O5_evap_Franta2015, or Ta2O5_IBAD_Gao2012 above 400 nm, or a constant index"
   "MgF2", "0.029992-2.001460", "fuv_oriented_table", "FUV-oriented table; check visible/NIR k before coating work", "6.217854e-04", "3.202473e-04", "Use MgF2_Dodge1984_o, your own film or a constant index"
   "LaF3", "0.029927-2.006630", "fuv_oriented_table", "FUV-oriented table; check visible/NIR k before coating work", "7.329636e-04", "3.722347e-04", "Add your own film with add_material_to_nk_database or use a constant index"
   "CeF3", "0.029799-2.017000", "fuv_oriented_table, k_overestimated_visible", "FUV-oriented table; k is too high for low-loss coatings", "3.751821e-03", "1.857795e-03", "Add your own film with add_material_to_nk_database or use a constant index"
   "ZnS", "0.221400-2.000000", "k_overestimated_visible", "k is too high for low-loss coatings; table starts at 0.2214 um, so fuv_oriented_table is not set", "4.041743e-02", "2.389500e-02", "Check visible k; add your own film with add_material_to_nk_database"
   "Si", "2.000000-20.000000", "ir_only", "IR only; visible/NIR is clamped to the 2 um end", "out of table", "out of table", "Use Si only inside 2-20 um; use Si_Green2008 or Si_Schinke2015 for 0.25-1.45 um"
   "Kischkat_Al2O3", "1.539410-14.285710", "ir_only", "IR only; table starts at 1.54 um so there is no visible data", "out of table", "out of table", "Use only inside 1.54-14.29 um; add a visible dataset for visible work"
   "Kischkat_AlN", "1.538460-14.285710", "ir_only", "IR only; table starts at 1.54 um so there is no visible data", "out of table", "out of table", "Use only inside 1.54-14.29 um; add a visible dataset for visible work"
   "Kischkat_Si3N4", "1.538460-14.285710", "ir_only", "IR only; table starts at 1.54 um so there is no visible data", "out of table", "out of table", "Use only inside 1.54-14.29 um; add a visible dataset for visible work"
   "Kischkat_SiO2", "1.538460-14.285710", "ir_only", "IR only; table starts at 1.54 um so there is no visible data", "out of table", "out of table", "Use only inside 1.54-14.29 um; add a visible dataset for visible work"
   "Kischkat_TiO2", "1.538460-14.285710", "ir_only", "IR only; table starts at 1.54 um so there is no visible data", "out of table", "out of table", "Use only inside 1.54-14.29 um; add a visible dataset for visible work"

The assignment follows the measured ranges: ``fuv_oriented_table`` is set only
when the measured table starts at or below 0.05 µm.  MgF2, LaF3 and CeF3 start
near 0.03 µm and carry it.  ZnS starts at 0.2214 µm, so it does not carry the
flag.  ``k_overestimated_visible`` is set when the measured ``k`` at 0.55 µm is
at least SiO2's, which is the case for SiO2, Ta2O5, CeF3 and ZnS.

Worked example: absorption of a 5 µm SiO2 film
----------------------------------------------

The table's ``k`` alone predicts the loss of a thick film.  This example builds
air | 5 µm SiO2 | air at 550 nm and normal incidence from the table's ``n`` and
``k``, then reports ``A = 1 - R - T``.  The exact code below is executed by
``tests/test_material_advisories.py`` and compared with Byrnes ``tmm`` 0.2.0 in
float64.

.. literalinclude:: ../../../tests/test_material_advisories.py
   :language: python
   :start-after: # WORKED-EXAMPLE-START
   :end-before: # WORKED-EXAMPLE-END

Absorption: ``A = 0.1893`` (18.93 %).  The rough estimate
``A_rough = 1 - exp(-4 pi k d / lambda)`` with the same ``k`` gives
``A_rough = 0.197``, so the 5 µm film loses roughly a fifth of the light.  A
real low-loss silica coating film has ``k`` several orders of magnitude smaller.

What to do instead
------------------

- Use one of the newer named materials: ``"SiO2_Malitson1965"`` for fused silica,
  ``"SiO2_sputter_Lemarchand2013"``, ``"Ta2O5_evap_Franta2015"`` and others for
  films. :doc:`materials` explains the names and how to choose.
- Load a page of refractiveindex.info, or your own measured film, see
  :doc:`user_materials`.
- Use a constant complex index for a quick estimate when dispersion is not the
  point of the calculation.

A wavelength outside a table is clamped to the table end, not extrapolated; see
:doc:`conventions` for the ``out_of_range`` options.
