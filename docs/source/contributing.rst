Contributing
============

We warmly welcome contributions from the community to improve TMMax. This project thrives thanks to the collaborative effort of researchers, engineers, and enthusiasts in the field of optical multilayer thin-film simulations. Whether you are fixing a bug, suggesting a new feature, improving documentation, or enhancing performance, your input is highly valued and appreciated.

.. admonition:: Reporting a bug

   Use the bug-report form on GitHub and paste the output of

   .. code-block:: bash

      python -c "import tmmax; tmmax.show_versions()"

   It lists the tmmax version, the install path and commit, Python, NumPy and the
   JAX backend and devices. The install path may contain your user name; you can
   redact it. Include a minimal script and the expected versus actual numbers,
   shapes and dtypes.

For the compatibility, deprecation and "Changed results" rules, see the :doc:`policy`.
For the tolerance tiers, the golden-master tests and how to add or flip a golden case, see
:doc:`dev/numerical_contract`. Every bug fix needs a golden case before the fix.

What is public
--------------

Every name without a leading underscore in the nine legacy modules (``tmm``, ``angle``,
``wavevector``, ``fresnel``, ``reflect_transmit``, ``cascaded_matmul``, ``data``,
``analysis`` and ``plots``) is part of the public API, including names re-exported from
another tmmax module. The list is :doc:`api_stability`. Its machine form is the frozen
snapshot ``tests/api/public_api_v1.json``, checked by ``tests/api/test_public_api.py``:
module path, name, argument names and order, kinds, defaults and the plain-tuple return
container must not change. New arguments are only added as keyword-only parameters with a
default that keeps the old behaviour. A deliberate change edits the snapshot by hand, adds
an entry to its ``planned_relaxations`` list and a CHANGELOG line in the same pull request,
so the snapshot is never loosened silently.

Ways You Can Contribute
-----------------------

1. **Reporting Issues**  
   If you encounter a bug, unexpected behavior, or have a question about the functionality of TMMax, please report it by `opening an issue <https://github.com/bahremsd/tmmax/issues>`_. Providing detailed information, including code snippets, error messages, and steps to reproduce the issue, helps the community address it more efficiently.

2. **Suggesting Features**  
   We are always looking to improve TMMax with new features and optimizations. If you have an idea that could enhance the functionality, usability, or performance of TMMax, please share it via an issue. This opens a collaborative discussion and allows the community to provide feedback, refine the idea, and implement it effectively.

3. **Contributing Code**  
   Contributions of code are highly encouraged. This can include bug fixes, optimizations, new features, or enhancements to existing functionality. To contribute code:

   - Fork the repository on GitHub.
   - Create a new branch with a descriptive name for your work.
   - Implement your changes, ensuring that they follow the coding standards and style conventions of TMMax.
   - Test your changes thoroughly using the provided test suite (see section below).
   - Submit a pull request, providing a clear description of the modifications and their purpose.

   The development setup commands live in the repository's ``CONTRIBUTING.md``
   ("Development setup"). That file is the single copy; this page does not repeat them.

4. **Improving Documentation**  
   Well-written documentation is crucial for the adoption and usability of TMMax. You can help by:

   - Clarifying explanations.
   - Adding examples or tutorials.
   - Correcting typographical errors.
   - Updating information about new features or changes.

5. **Community Engagement**  
   Participation in discussions, helping others solve problems, and providing feedback on ongoing contributions strengthens the TMMax community. Your engagement ensures that the repository continues to grow as a collaborative and inclusive platform.


Contributing a material
-----------------------

Every material is two data files, ``tmmax/nk_data/numpy/<Name>.npy`` (shape
``(3, N)`` = ``[wavelength_um, n, k]``) and ``tmmax/nk_data/csv/<Name>.csv``
(header ``wavelength_in_um,n,k``), plus one record in
``tmmax/nk_data/provenance.json``. Run the validator before you open a pull
request:

.. code-block:: bash

   python -m tmmax.materials.validate tmmax/nk_data

It needs only NumPy and the standard library, reads the raw files (never the
table cache), and exits non-zero when any issue has severity ``error``. A
``warning`` (a possible splice, a narrow range) does not fail the command but
must be explained in the pull request; never edit an existing table to silence
it, because the data files never change. The jump check flags
``|dn|/n > 0.1`` and ``|dlog10 k| > 1`` between neighbours; values of ``k``
below ``1e-12`` are treated as numerical noise. The unit check flags wavelengths
outside ``1e-3 .. 1e4`` micrometres, so a table in metres or in nanometres above
10000 nm is caught; a table in nanometres below 10000 nm is **not** detected by
this check. Fill the provenance fields from a real source; use
``"licence": "unknown"`` rather than guessing.

Testing and Development
-----------------------

The full testing guide (development setup, the default, slow, x64 and benchmark
runs, the marker table and how to test the built wheel) lives in the repository's
``CONTRIBUTING.md``. That file is the single copy of the commands; this page does
not repeat them.

TMMax uses **pytest** for automated testing and ``pyproject.toml`` for dependency
management. Before submitting code, please ensure that all tests pass successfully.

Run ``pytest -m "not slow"`` locally. Continuous integration also runs the golden
and reference tests in float64 mode (``JAX_ENABLE_X64=1``), the property-based
invariance tests (marker ``property``, ``ci`` Hypothesis profile), and the
JAX-transform tests. Every new function ships a gradient test under
``tests/gradients/`` (marker ``jax_transforms``, checked against central finite
differences); the x64 CI job runs the ``jax_transforms`` marker too. It also
compares the frozen golden outputs on a pinned JAX and builds the wheel, running the
tests against it from outside the repository. A separate nightly workflow runs the
``property`` tests with the ``nightly`` Hypothesis profile (1000 examples).

Add an invariant in three steps
-------------------------------

The property tests live under ``tests/properties/`` and check physical statements
that must hold for every stack (energy conservation, layer splitting, ``s = p`` at
normal incidence, reciprocity, bounds). To add one:

1. **Strategy.** Extend a strategy in ``tests/properties/strategies.py`` or add a
   new one. Draw only values, never shapes: ``N`` is parametrized in the test, and
   every new shape recompiles the jitted kernel.
2. **Property.** Add the test in ``tests/properties/`` as an independent physical
   statement. Do not copy the kernel's output as the expected value; compare two
   configurations of the kernel or a closed form, and let Hypothesis shrink a
   failing input.
3. **Tolerance.** Pick it from the output dtype and write the reason next to it:
   in float32 use ``1e-5`` for energy (P1), layer split (P2 split, the T2 cap),
   reciprocity (P4, the T2 cap) and the ``R + T <= 1`` bound (P5, the same rounding
   scale as P1 because ``k = 0`` is a valid absorptive-strategy draw); ``2e-6`` for
   medium insertion (P2 insert); ``1e-6`` for ``s = p`` at normal incidence (P3) and
   batched-vs-loop (P6); in float64 use ``1e-10`` for every invariant and
   ``R + T <= 1 + 1e-10`` for P5. If an invariant fails on master in a normal
   regime, that is a real bug: register a strict-xfail ``known_bug`` case instead of
   loosening the tolerance.

Linting and Code Style
----------------------

Before submitting a pull request, ensure that your code follows the TMMax style
conventions and passes linting. The commands are in the repository's
``CONTRIBUTING.md`` ("Linting and formatting"); this page does not repeat them.


Guidelines for Contributions
----------------------------

- Ensure your contributions are compatible with Python 3 and follow the TMMax code conventions.
- Include appropriate tests and validation for any new functionality.
- Maintain clear, concise, and professional documentation for your additions or modifications.
- Be respectful and considerate in all discussions and feedback.


How to add an example
---------------------

The original of a notebook example is ``docs/source/examples/<name>.ipynb``. It is
rendered by Sphinx and executed in CI, so it must run top to bottom ("Restart and run
all") without touching the repository. The folder ``examples/`` holds copies for people
who look at the repository; ``python docs/tools/build_examples.py`` makes them.

Choose a name that starts with the topic and says what the notebook shows, such as
``materials_add_your_own``.

1. **Copy the first cell.** Every notebook starts with the same cell:

   .. skip: notebook magic

   .. code-block:: python

      import os
      import sys

      if "google.colab" in sys.modules:            # Colab only; never runs in CI
          %pip install -q "tmmax>=2.0.0"           # pin = version that has the functions used

      FAST = os.environ.get("TMMAX_DOCS_FAST") == "1"   # CI sets 1: small grids
      N_WL, N_ANGLE = (60, 60) if FAST else (1000, 1000)

   Use ``N_WL`` and ``N_ANGLE`` for every grid size instead of a literal; pull requests
   run the small grid, the weekly docs job runs the full one. A notebook that needs
   float64 turns it on in the first code cell, before any JAX call:
   ``jax.config.update("jax_enable_x64", True)``.

2. **Store no outputs.** Clear them before committing
   (``jupyter nbconvert --clear-output --inplace <notebook>``). Stored outputs make the
   JSON unreadable in review; CI produces the figures.

3. **Add the badge.** Run ``python docs/tools/add_colab_badge.py``; the script is
   idempotent and puts the "Open in Colab" badge in front of the setup cell, pointing at
   the notebook's own path.

4. **Write no files.** Do not call ``plt.savefig``; nbsphinx keeps the figure in the
   page. A cell that must write (for example the ``add_material_to_nk_database`` demo)
   uses the reserved name ``docs_demo_material`` and ends with a cell that removes the
   two files it made. A notebook that leaves a file behind fails the "no stray files"
   step of CI.

5. **Add one assert cell.** After the science cell, check the physics rather than the
   exact numbers, for example that the first angle is exactly zero and that s and p
   agree there:

   .. skip: part of a notebook

   .. code-block:: python

      assert float(angle_of_incidences[0]) == 0.0
      assert float(jnp.abs(R_s[0, :] - R_p[0, :]).max()) < 1e-6

6. **Keep the shared colour scale.** In a heat map of s and p side by side, compute one
   ``vmin``/``vmax`` from both polarizations so the two panels stay comparable
   (``min_reflectance = min(jnp.min(result_s[0]), jnp.min(result_p[0]))`` and likewise
   for ``max``). This is the rule from issue #47.

7. **Register it.** Add the name of the notebook to a table and to the ``toctree`` below it in ``docs/source/examples/index.rst``. Workshop notebooks belong to
   ``docs/source/tmmax_workshops/itu.rst``. Then run ``python docs/tools/build_examples.py``. ``tests/test_notebooks_lint.py`` fails when a notebook is in no toctree or its copy is out of date; it also checks the badge URL, the absence of
   outputs and execution counters, the Colab guard around ``pip``, and that no ``savefig`` call is left.


Contact and Collaboration
-------------------------

For collaboration inquiries or questions that do not fit into GitHub issues, you can contact the maintainer directly via email. We are eager to work with individuals who are passionate about optical thin-film simulations and high-performance computational methods. Collaborative contributions not only improve TMMax but also foster knowledge sharing and innovation within the scientific community.

We appreciate your interest and efforts in contributing to TMMax. Your involvement helps ensure that the project remains cutting-edge, reliable, and accessible to researchers, engineers, and students worldwide.


How releases work
-----------------

A release is a tag ``vX.Y.Z`` that must match ``tmmax.__version__``, ``CHANGELOG.md`` and ``CITATION.cff``; pushing it runs ``.github/workflows/release.yml``, which builds and tests the wheel once, publishes with PyPI trusted publishing, and creates the GitHub release (see ``RELEASING.md``).


Where new code goes
-------------------

New modules follow the package layers and rules in :doc:`dev/extension_contract`; the numerical guarantees
of the old functions are in :doc:`dev/numerical_contract`. Run ``lint-imports`` before you commit.
