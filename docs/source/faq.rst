FAQ / Troubleshooting
=====================

Welcome to the TMMax FAQ and Troubleshooting guide. This section provides answers to common questions, issues, and guidance to help you efficiently use TMMax.

Frequently Asked Questions
--------------------------

**Q1: How do I install TMMax?**  
A1: You can install TMMax via pip:

   .. code-block:: bash

      pip install tmmax

   For a clean environment, it is recommended to create a Python virtual environment before installation. If you don’t have one, you can create it using:

   .. code-block:: bash

      python -m venv tmmax_env
      source tmmax_env/bin/activate   # On Linux/macOS
      tmmax_env\Scripts\activate      # On Windows

**Q2: What Python versions are supported?**  
A2: TMMax is compatible with Python 3.11 or newer.

**Q3: How do I report a bug or request a feature?**  
A3: Please open an issue on the TMMax GitHub repository:  
`TMMax Issues <https://github.com/bahremsd/tmmax/issues>`_

**Q4: I encounter an error importing TMMax modules. What should I do?**  
A4: This usually occurs when dependencies are missing or your environment is misconfigured. Try reinstalling TMMax in a clean virtual environment:

.. code-block:: bash

   pip uninstall tmmax
   pip install tmmax

Also verify that JAX and other required packages are installed correctly.

**Q5: Can I pass numbers or Material objects to ``tmm()``?**  
A5: Not to the legacy ``tmm()``: ``material_list`` takes material-name strings only, and
``thickness_list``, ``wavelength_arr`` and ``angle_of_incidences`` take JAX arrays, NumPy
arrays or Python lists. To build a stack from numbers (for example ``1.80``) or ``Material``
objects, use ``tmmax.make_stack()`` and ``tmmax.spectrum()``, see :doc:`user_guide/new_api`.

**Q6: Why does my angle raise "angles of incidence must be between 0 degree and 90 degree" when I passed degrees?**  
A6: Angles are in **radians**, not degrees. The message keeps the historical word "degree"
for backward compatibility, but the check compares against ``pi/2``. Convert with
``np.deg2rad`` or multiply by ``np.pi/180``, for example
``np.linspace(0, np.deg2rad(70), 100)``. Passing ``np.linspace(0, 70, 100)`` is read as
radians and raises.

**Q7: What does ``thickness_sensitivity`` compute?**  
A7: The mean absolute change in reflectance and transmittance when layer thicknesses
are randomly wrong. For each of the ``N = sensitivity_analysis_sample_num`` samples it
draws a perturbed stack with ``generate_random_deviated_thicknesses`` (row 0 is the
nominal stack, every other row lies within +/- ``thickness_deviation_list`` percent of
the nominal thickness), runs ``tmm()`` on it and returns the mean of
``|R(sample) - R(nominal)|`` and ``|T(sample) - T(nominal)|`` over all ``N`` samples.
Because the nominal sample contributes zero but is counted in the divisor, the result
is ``(N - 1) / N`` of the mean over the perturbed samples. The deviation list is a
maximum in percent per layer, **not** a standard deviation, and the per-layer error is
bimodal: mostly near +/- half of the maximum and rarely near zero. The exact numbers
depend on the JAX PRNG flag ``jax_threefry_partitionable`` and on x32/x64. For
production tolerances use ``tmmax.manufacturing``, see :doc:`user_guide/manufacturing`.

Troubleshooting Common Issues
-----------------------------

**Issue 1: Jupyter Notebook integration doesn’t display TMMax figures**  
- Ensure you have activated the correct environment where TMMax is installed.  
- Check that `%matplotlib inline` is set at the top of your notebook.  
- Update Matplotlib and JAX to the latest versions.

**Issue 2: “ModuleNotFoundError” for JAX or TMMax**  
- Verify that your Python environment contains all dependencies: `jax`, `jaxlib`, `matplotlib`, `numpy`.  
- Activate the virtual environment where TMMax is installed before running Python or Jupyter Notebook.

**Issue 3: Errors in multilayer stack simulations**  
- Double-check your input arrays for layer thicknesses and material lists.  
- Ensure material properties are defined in your TMMax database.  
- If using custom material data, confirm the interpolation functions are correctly set.

Need More Help?
---------------

If your question is not answered here, please consult the `TMMax Documentation <https://tmmax.readthedocs.io>`_, the :doc:`Known issues and affected versions <known_issues>` page, or open a GitHub issue for assistance.

