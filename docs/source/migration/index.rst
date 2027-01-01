Coming from another code
========================

.. admonition:: Units first

   tmmax uses **metres** and **radians**. A thickness of ``100`` means 100 metres; ``make_stack`` refuses it with a hint. Write ``100e-9`` or
   ``100 * tmmax.units.nm``.

Two ways lead to tmmax:

1. **Change one line.** ``import tmmax.compat.tmm as tmm`` runs a script that was written for Byrnes' ``tmm``. Any length unit works there. One wavelength and
   one angle per call, as before.
2. **Move to arrays.** ``make_stack`` and ``spectrum`` take all wavelengths and angles at once and work with ``jit``, ``vmap`` and ``grad``. This is where
   the speed comes from.

.. toctree::
   :maxdepth: 1

   from_tmm
   from_tmm_fast
   from_pymoosh
   glossary
   from_tmm_notebook
