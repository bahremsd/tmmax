From tmm_fast
=============

Both codes work on batches, take metres and radians, and differentiate through the stack. ``tmm_fast`` uses PyTorch, tmmax uses JAX. This page follows the
documentation of ``tmm_fast`` 0.3.1; its numbers were not compared with tmmax here.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``tmm_fast.coh_tmm(pol, N, T, Theta, lambda_vacuum)``
     - tmmax
   * - ``N``: ``(stacks, layers, wavelengths)``
     - the stack holds materials and evaluates them; for your own tables use ``tmmax.materials.from_arrays``
   * - ``T``: ``(stacks, layers)`` with ``inf`` at both ends
     - ``thickness (n_layers,)`` without the outer media, and ``jax.vmap`` or ``tmmax.batch`` over stacks
   * - ``Theta (angles,)``, ``lambda_vacuum (wavelengths,)``
     - ``angles``, ``wavelengths``
   * - result ``(stacks, angles, wavelengths)``
     - the same order
   * - first and last index must be real
     - the last medium may absorb
   * - ``inc_tmm(..., mask)``
     - ``incoherent=[...]``
   * - ``loss.backward()``
     - ``jax.grad(loss)``

Many thicknesses of one design:

.. code-block:: python

   import jax
   import numpy as np
   import tmmax

   wavelengths = np.linspace(400e-9, 800e-9, 101)
   stack = tmmax.tabulate(tmmax.make_stack([1.0, "TiO2", "SiO2", 1.52], [60e-9, 95e-9]), wavelengths)
   thickness = np.random.default_rng(0).uniform(20e-9, 200e-9, (64, 2))                     # (stacks, layers)
   R = jax.jit(jax.vmap(lambda d: tmmax.spectrum(stack.with_thickness(d), wavelengths).R))(thickness)
   assert R.shape == (64, 1, 101)

Different materials and different numbers of layers:

.. code-block:: python

   from tmmax import batch

   stacks = batch.batch_stacks([tmmax.make_stack([1.0, 2.3, 1.52], [60e-9]), tmmax.make_stack([1.0, 1.45, 2.0, 1.52], [80e-9, 50e-9])])
   assert batch.spectrum_batch(stacks, wavelengths).R.shape == (2, 1, 101)
