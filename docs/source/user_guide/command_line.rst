Stack files and the command line
================================

A stack file holds a stack and a sweep as text. It can live next to the measurement, in a repository or in an e-mail.

.. code-block:: bash

   pip install "tmmax[cli]"                    # adds PyYAML; JSON files work without it
   tmmax template -o coating.yaml              # an example to start from
   tmmax validate coating.yaml
   tmmax run coating.yaml -o result.csv        # --x64 for double precision

.. code-block:: yaml

   tmmax_stack: 1
   name: Anti-reflection coating on glass
   units: {length: nm, wavelength: nm, angle: deg}
   incident: Air
   layers:                                     # from the side of the light
     - {material: MgF2_Dodge1984_o, thickness: 99.6}
     - {material: 1.52, thickness: 1.0e+6, incoherent: true}
   exit: Air
   sweep:
     wavelength: {start: 400, stop: 800, num: 401}
     angle: [0, 30, 60]
     polarization: [s, p]                      # s, p or u
   outputs: [R, T, A]

* ``units`` is required. There are no silent guesses.
* A material is a name from the database, a number, or ``{n: 2.2, k: 0.01}``.
* Unknown keys are errors, and all problems of a file are reported at once.
* The table has one row per wavelength, angle and polarization. Its first line names the version of tmmax and the checksum of the file.
* ``tmmax guide`` prints a short guide to the library, and ``tmmax guide api --find cone`` searches the list of all functions (:doc:`ai_agents`).
* ``tmmax info SiO2_Malitson1965`` prints the source of a table. The exit code is 0 for success, 1 for a problem and 2 for a wrong command.

The same file in Python:

.. code-block:: python

   import numpy as np
   import tmmax
   from tmmax.io import stackfile

   spec = stackfile.parse_stack({
       "tmmax_stack": 1, "units": {"length": "nm", "wavelength": "nm", "angle": "deg"},
       "incident": "Air", "layers": [{"material": 1.38, "thickness": 99.6}], "exit": 1.52,
       "sweep": {"wavelength": [450, 550, 650]},
   })
   stack = tmmax.make_stack(**stackfile.to_make_stack_args(spec))
   wavelengths, angles = (np.array(g) for g in stackfile.grids_si(spec))
   print(tmmax.spectrum(stack, wavelengths, angles).R)
   text = stackfile.dump_stack(spec)           # JSON; stackfile.dump_stack(spec, "coating.yaml") writes a file

Editors check a file against ``tmmax/io/schema/stack-v1.json`` (JSON Schema).
