Your own materials and lab libraries
====================================

.. code-block:: python

   import numpy as np
   import tmmax
   np.savetxt("film.txt", [[400, 1.9, 0.02], [600, 1.85, 0.0], [800, 1.83, 0.0]])      # your file: wavelength in nm, n, k

   from tmmax.io import from_file, save_user_material, open_library
   film = from_file("film.txt", unit="nm", columns=("wl", "n", "k"))
   save_user_material(film, "MyFilm")            # per-user folder, survives upgrades
   tmmax.make_stack(["Air", "MyFilm", "SiO2"], [100e-9])

The per-user folder is ``tmmax.io.user_data_dir()``: ``~/.local/share/tmmax`` on Linux,
``%LOCALAPPDATA%\\tmmax\\data`` on Windows and ``~/Library/Application Support/tmmax`` on macOS. Set
``TMMAX_DATA_DIR`` to move it. ``tmm()`` finds these materials by name as well.

A shared lab library is any folder (for example a git repository) with ``numpy/<name>.npy``,
``csv/<name>.csv`` and ``meta/<name>.json``. Write to it with ``save_user_material(film, "MyFilm",
database=path)`` and use it with ``make_stack(..., database=path)``. Built-in names always win; a file with a
built-in name is ignored with a warning. Tables are validated before they are written.

``add_material_to_nk_database`` keeps working. It writes into the installed package by default, takes
``database=`` for another folder, and falls back to the user folder when the package is read-only.
