Measured data
=============

``tmmax.io.Measurement`` holds one data set in metres, radians and fractions. ``read_csv`` takes the units from the header and never guesses:

.. code-block:: text

   # sample: run 17
   wavelength[nm],angle[deg],T[%],sigma_T[%]
   400,0,81.2,0.3
   405,0,81.9,0.3

- Wavelength units: ``m, mm, um, nm, eV, cm-1``. Angles: ``rad, deg``. Values: ``R``, ``T``, ``A`` in ``1`` or ``%``; ``psi`` and ``delta`` in ``deg`` or ``rad``.
- Every value needs a standard deviation. Without a sigma column pass ``sigma=0.003`` or ``sigma_rel=0.01, sigma_floor=0.002``.
- ``select`` cuts a range, ``as_grid`` turns complete (angle, wavelength) lists into a grid.

``read_ellipsometer`` reads text exports of WVASE and CompleteEASE and Horiba ``.spe`` files. These readers were written from descriptions of
the formats and tested with synthetic files only: compare your first file with the vendor program, Delta above all.
