Map of the functions of version 1
=================================

Every public name of tmmax 1.1.4 has one row. The strategy says how the name is kept:

- **F** (frozen): the old code. Only bug fixes with a new reference may change its numbers.
- **A** (alias): the name points to another function of the package.
- **W** (wrapper): a thin edge function over newer code. Its default results are the same bits.

Kernels for reflection and transmission are never **W**: they keep the old mathematics. Users who want the new core
call ``tmmax.spectrum`` or ``tmm(..., method="stable")``.

.. csv-table::
   :file: legacy_map.csv
   :header-rows: 1

When you touch a frozen function, run ``pytest tests/golden tests/api`` first and afterwards. A name may move from **F** to
**W** only with a golden test that shows equal bits.
