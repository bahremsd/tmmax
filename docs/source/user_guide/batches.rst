Many stacks at once
===================

.. code-block:: python

   import jax
   import numpy as np
   from tmmax import batch, make_stack, materials as mat

   wavelengths, angles = np.linspace(500e-9, 700e-9, 51), np.array([0.0, 0.5])
   stack_a = make_stack([1.0, 2.3, 1.52], [60e-9])
   stack_b = make_stack([1.0, 2.3, 1.45, 1.52], [60e-9, 90e-9])
   stack_c = make_stack([1.0, 1.45, 2.3, 1.45, 1.52], [90e-9, 60e-9, 90e-9])

   stacks = batch.batch_stacks([stack_a, stack_b, stack_c])      # different lengths are padded
   out = batch.spectrum_batch(stacks, wavelengths, angles)       # leaves (3, n_angles, n_wl)

   materials = [mat.constant(1.45), mat.constant(1.8), mat.constant(2.3)]
   data = batch.random_stacks(jax.random.key(0), n_stacks=1000, n_layers=(2, 12), materials=materials,
                              thickness_range=(10e-9, 200e-9))
   out = batch.spectrum_batch(data, wavelengths, chunk_size=512)

Padding uses layers of zero thickness made of the exit medium; they reflect exactly nothing and transmit everything. ``chunk_size`` bounds the memory:
``suggest_chunk_size`` gives a start value. All stacks of a batch share the tuple of materials, and changing the layout does not compile again.
