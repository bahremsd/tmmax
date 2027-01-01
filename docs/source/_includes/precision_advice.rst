.. note::

   **Which precision should I use?** tmmax stays in float32 by default. Switch
   to x64 by setting ``JAX_ENABLE_X64=1`` before the process starts, or by
   calling ``jax.config.update("jax_enable_x64", True)`` once in a fresh process
   before any array or computation is created. tmmax never changes this setting
   itself.

   Use x64 when you need more than about 200 layers, when ``T`` is below about
   ``1e-6`` and relative accuracy matters, for group delay and GDD (phase
   derivatives, #17), for fits that report uncertainties (#50), for ellipsometry
   ``Delta`` near 0 or 180 degrees, and for any case where ``R`` or ``T`` is near
   0 or 1 and you need many digits.

   The built-in material tables are float32, so they limit material accuracy to
   about ``1e-7`` relative even in x64. ``tmmax.spectrum`` computes in the precision
   of the thicknesses of the stack: there is no separate option for the precision.

   See the :ref:`accuracy page <accuracy>` for the measured float32 and x64
   errors from 1 to 1000 layers.
