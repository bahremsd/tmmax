How to be fast
==============

JAX compiles a program for every new combination of shapes and then runs it very quickly. The rules below follow from that; :doc:`../examples/performance` shows
them with times, and :doc:`benchmarks` has measured tables.

Rules
-----

1. **Build the stack once.** ``make_stack`` reads files and checks inputs. Inside a loop change only the numbers: ``stack.with_thickness(d)``.
2. **Evaluate the materials once.** ``tmmax.tabulate(stack, wavelengths)`` replaces tables and formulas by their values on your grid.
3. **Put** ``jax.jit`` **around the whole calculation**, for example the loss, not around its parts.
4. **Keep the shapes.** A new number of layers, angles or wavelengths compiles again. Layers of zero thickness keep a shape (``tmmax.batch.pad_stack``), and
   ``tmmax.perf.bucketed_spectrum`` pads to a few standard sizes.
5. **Use** ``jax.vmap`` **instead of a Python loop** over designs, or ``tmmax.batch`` for stacks of different materials.
6. **Ask for both polarizations at once** with ``polarization="both"`` or ``"u"``.
7. **Limit the memory of large grids** with ``chunk_size=``. Gradients need two to three times the memory; the core has ``remat=True`` for very deep stacks.
8. **Time it correctly.** JAX returns before the work is done: ``jax.block_until_ready(result)``.

.. code-block:: python

   import jax
   import numpy as np
   import tmmax

   wavelengths = np.linspace(400e-9, 800e-9, 201)
   stack = tmmax.tabulate(tmmax.make_stack(["Air", "TiO2", "SiO2", 1.52], [60e-9, 90e-9]), wavelengths)

   @jax.jit
   def loss(thickness):
       return tmmax.spectrum(stack.with_thickness(thickness), wavelengths).R.mean()

   loss(stack.thickness)                                   # compiles
   loss(1.1 * stack.thickness)                             # runs

Compile once per computer
-------------------------

.. code-block:: python

   from tmmax import perf

   folder = perf.enable_compilation_cache("compiled")      # without an argument: a folder of your user account

The next Python process loads the program from this folder. The function changes the global configuration of JAX; it is the only one in tmmax that does.
The environment variable ``JAX_COMPILATION_CACHE_DIR`` does the same. The files are programs, so nobody else may write to the folder.

``perf.compile_spectrum(stack, wavelengths, compile_mode="fast")`` compiles with less optimization, for a calculation that runs once.

Single or double precision
--------------------------

Single precision is the default of JAX and enough for spectra: errors stay near 1e-6 for 10 and 1e-4 for 400 layers. Take double precision
(``jax.config.update("jax_enable_x64", True)``) for fits, phase derivatives, very thick layers and reference values. It costs about a factor of two on a processor.
Graphics cards for games compute double precision up to 64 times slower; data-centre cards about twice.

Graphics cards and several devices
----------------------------------

tmmax runs on every device of JAX without changes. Small problems are faster on a processor, because every call to a graphics card costs some tens of microseconds.
It pays for large grids and batches of designs.

* ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` stops JAX from taking most of the memory at the start.
* ``perf.sharded_spectrum(stack, wavelengths)`` spreads the wavelengths (or ``axis="angle"``) over all devices. ``perf.device_mesh(2)`` takes the first two.

Very deep stacks
----------------

The layers are joined in a loop, one after the other. A graphics card waits at every step, so the time grows with the number of layers and hardly with the
size of the grid. ``spectrum(..., combine="associative")`` joins neighbours in pairs instead, in about log2(N) steps. On a Tesla T4 this is 7 to 8 times
faster at 100 layers and 30 to 45 times at 1000 layers, and gradients gain as much (:doc:`benchmarks`). On a processor the loop is usually faster, up to twice,
so it stays the default.

The results are the same up to rounding. The largest errors in single precision are 4e-4 and 6e-4 at 1000 random layers for the loop and the pairs, 6e-4 and 7e-4
at 10 000: use double precision there. Numbers of single layers (fields, absorption per layer) need the loop.

Look inside
-----------

``jax.profiler.trace("folder")`` records a timeline for Perfetto. ``jax.config.update("jax_log_compiles", True)`` prints every compilation, which finds the shape
that changes.
