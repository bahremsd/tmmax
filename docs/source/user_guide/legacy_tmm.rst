.. role:: tmmgreen

The tmm() function of version 1.0
=================================

``tmm()`` keeps working in every release with the same arguments and the same numbers; new code is shorter with :doc:`../quickstart`. :doc:`which_api`
compares the two. This page shows the full workflow with ``tmm()``.

In this section, we demonstrate how to use :tmmgreen:`TMMax` to compute and visualize the reflection and transmission spectra of a multilayer thin-film stack. This walkthrough aims to guide you through each step of the process: from defining the material structure and simulation parameters to extracting the optical response under different polarizations.  

.. figure:: ../_static/quickstart_stack.png
   :alt: Coherent stack composed of high- and low-refractive-index layers.
   :align: center
   :figwidth: 50%

Here, we consider a **coherent multilayer system** composed of alternating high- and low-refractive-index layers, arranged as:  

.. math::

   [ \text{Air}, \text{Y}_{2}\text{O}_{3}, \text{TiO}_{2}, \text{Y}_{2}\text{O}_{3}, \text{TiO}_{2}, \text{Y}_{2}\text{O}_{3}, \text{TiO}_{2}, \text{SiO}_{2} ]


This example serves as an accessible introduction to :tmmgreen:`TMMax` and illustrates the workflow from simulation setup to data visualization.



Step 1: Import the Required Libraries
--------------------------------------

The first step is to import the numerical and simulation libraries. We rely on ``jax.numpy`` for defining arrays (angles of incidence, wavelengths, and thicknesses) because :tmmgreen:`TMMax` is built to leverage JAX’s performance and automatic differentiation capabilities. The core :tmmgreen:`TMMax` simulation engine is accessed through the ``tmm`` function:

.. code-block:: python

   import jax.numpy as jnp
   from tmmax.tmm import tmm

- ``jax.numpy``: Provides the same interface as NumPy but supports JAX’s accelerated computations on CPU, GPU, or TPU.  
- ``tmm`` The transfer matrix method solver from :tmmgreen:`TMMax`, which computes reflection (R) and transmission (T) spectra for multilayer thin-film stacks.  



Step 2: Define the Multilayer Structure and Simulation Parameters
-----------------------------------------------------------------

Next, we describe the multilayer structure and specify the simulation parameters. The materials are defined as a Python list, and the thickness values are assigned using a JAX array (``jnp.array``). We also define the wavelength range and the angular range of incidence:

.. code-block:: python

   material_list = ["Air", "Y2O3", "TiO2", "Y2O3", "TiO2", "Y2O3", "TiO2", "SiO2"]
   thickness_list = jnp.array([630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9])  
   wavelength_arr = jnp.linspace(500e-9, 700e-9, 1000)
   angle_of_incidences = jnp.linspace(0, (70*jnp.pi/180), 1000)

- ``material_list``: Defines the sequence of layers in the multilayer stack. The first layer is air (ambient), followed by alternating layers of Y₂O₃ (yttrium oxide) and TiO₂ (titanium dioxide), and finally SiO₂ (substrate).  
- ``thickness_list``: Specifies the physical thickness of each thin film in the stack, in meters. For example, Y₂O₃ layers are 630 nm thick, while TiO₂ layers are 200 nm thick.  
- ``wavelength_arr``: The spectral range for simulation, spanning from 500 nm to 700 nm with 1000 sampling points.  
- ``angle_of_incidences``: The incidence angle range, sweeping from 0° (normal incidence) up to 70°, also sampled at 1000 points.  

.. note::

   Some bundled tables are too lossy for low-loss coating work even inside their
   measured range, and some end before common wavelengths, so values outside are
   silently clamped. See :doc:`data_limits` before using ``SiO2``,
   ``Ta2O5``, ``MgF2``, ``LaF3``, ``CeF3``, ``ZnS`` or ``Si``.



NumPy and Python lists
~~~~~~~~~~~~~~~~~~~~~~

The three array arguments also accept NumPy arrays and Python lists, so a NumPy workflow
does not need to wrap them by hand. Angles stay in radians:

.. code-block:: python

   import numpy as np

   R_s, T_s = tmm(material_list = material_list,
                  thickness_list = np.array([630e-9, 200e-9, 630e-9, 200e-9, 630e-9, 200e-9]),
                  wavelength_arr = np.linspace(500e-9, 700e-9, 1000),
                  angle_of_incidences = np.linspace(0, 70*np.pi/180, 1000),
                  polarization = 's')



Step 3: Choose Polarization and Run the Simulation
--------------------------------------------------

The reflection and transmission depend on the polarization of light. :tmmgreen:`TMMax` allows us to compute spectra for **s-polarized** (perpendicular) and **p-polarized** (parallel) light. We first calculate the spectra for s-polarized light:

.. code-block:: python

   polarization = 's'

   R_s, T_s = tmm(material_list = material_list,
                  thickness_list = thickness_list,
                  wavelength_arr = wavelength_arr,
                  angle_of_incidences = angle_of_incidences,
                  polarization = polarization)

- ``polarization = 's'``: Specifies s-polarization.  
- ``R_s``, ``T_s``: Arrays containing the reflectance and transmittance, respectively, as functions of wavelength and angle of incidence.  

We can repeat the calculation for **p-polarized light** by changing the polarization parameter:

.. code-block:: python

   polarization = 'p'

   R_p, T_p = tmm(material_list = material_list,
                  thickness_list = thickness_list,
                  wavelength_arr = wavelength_arr,
                  angle_of_incidences = angle_of_incidences,
                  polarization = polarization)



Step 4: Visualize Reflection and Transmission
---------------------------------------------

Finally, we visualize the computed reflection and transmission spectra. The plots provide an intuitive understanding of how the multilayer stack interacts with incoming light. Reflection and transmission spectra are often complementary, showing how much light is reflected versus transmitted at different wavelengths and angles.

**Reflection Spectrum:**

.. code-block:: python

    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import ImageGrid

    # Set up figure and image grid
    fig = plt.figure(figsize=(10, 5))

    grid = ImageGrid(fig, 111,
                    nrows_ncols=(1,2),
                    axes_pad=0.65,
                    share_all=True,
                    cbar_location="right",
                    cbar_mode="single",
                    cbar_size="5%",
                    cbar_pad=0.25,
                    )

    # Add data to image grid
    min_reflectance = min(jnp.min(R_s), jnp.min(R_p))
    max_reflectance = max(jnp.max(R_s), jnp.max(R_p))
    i = 0
    for ax in grid:
        if i == 0:
            im = ax.imshow(R_s*100, cmap='Spectral', aspect=200/70, extent=[500, 700, 0, 70],
                           origin='lower', vmin=min_reflectance*100, vmax=max_reflectance*100)
            ax.set_title("s-polarization")
        if i ==1:
            im = ax.imshow(R_p*100, cmap='Spectral', aspect=200/70, extent=[500, 700, 0, 70],
                           origin='lower', vmin=min_reflectance*100, vmax=max_reflectance*100)
            ax.set_title("p-polarization")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Incident angle ($^o$)")
        i += 1

    # Colorbar
    ax.cax.colorbar(im, label='Reflectance (%)')
    plt.show()

.. figure:: ../_static/quickstart_reflection.png
   :alt: Reflection spectrum
   :align: center
   :figwidth: 100%

   Reflection spectrum of the multilayer stack for s-polarized light. The figure shows reflection intensity as a function of both wavelength and angle of incidence.



**Transmission Spectrum:**

.. code-block:: python

    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import ImageGrid

    # Set up figure and image grid
    fig = plt.figure(figsize=(10, 5))

    grid = ImageGrid(fig, 111,
                    nrows_ncols=(1,2),
                    axes_pad=0.65,
                    share_all=True,
                    cbar_location="right",
                    cbar_mode="single",
                    cbar_size="5%",
                    cbar_pad=0.25,
                    )

    # Add data to image grid
    min_transmittance = min(jnp.min(T_s), jnp.min(T_p))
    max_transmittance = max(jnp.max(T_s), jnp.max(T_p))
    i = 0
    for ax in grid:
        if i == 0:
            im = ax.imshow(T_s*100, cmap='Spectral', aspect=200/70, extent=[500, 700, 0, 70],
                           origin='lower', vmin=min_transmittance*100, vmax=max_transmittance*100)
            ax.set_title("s-polarization")
        if i ==1:
            im = ax.imshow(T_p*100, cmap='Spectral', aspect=200/70, extent=[500, 700, 0, 70],
                           origin='lower', vmin=min_transmittance*100, vmax=max_transmittance*100)
            ax.set_title("p-polarization")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Incident angle ($^o$)")
        i += 1

    # Colorbar
    ax.cax.colorbar(im, label='Transmittance (%)')
    plt.show()

.. figure:: ../_static/quickstart_transmission.png
   :alt: Transmission spectrum
   :align: center
   :figwidth: 100%

   Transmission spectrum of the multilayer stack for s-polarized light. The figure shows transmission intensity as a function of both wavelength and angle of incidence.



The plotted figures for reflection and transmission provide valuable insights into the system’s optical performance. In practice, such simulations form the foundation of **thin-film engineering**, where optimized stacks are designed for applications like anti-reflection coatings, high-reflectivity mirrors, and optical filters. :tmmgreen:`TMMax` makes this process accessible and efficient, combining numerical accuracy with computational speed.  


Differentiation
---------------

:tmmgreen:`TMMax` kernels are pure JAX functions, so ``jax.grad`` works on them. Write a
scalar loss and differentiate it. The example below returns the total reflectance plus
half the transmittance and differentiates with respect to the layer thicknesses:

.. code-block:: python

    import jax
    import jax.numpy as jnp
    from tmmax.data import create_data, material_distribution_to_set
    from tmmax.tmm import vectorized_coh_tmm

    material_set, distribution = material_distribution_to_set(["Air", "TiO2", "SiO2", "TiO2", "Air"])
    data = create_data(material_set)
    wavelengths = jnp.array([500e-9, 550e-9, 600e-9])
    angles = jnp.array([0.0, 0.3])
    polarization = jnp.array([False])  # s

    def loss(d_nm):
        R, T = vectorized_coh_tmm(data, distribution, d_nm * 1e-9, wavelengths, angles, polarization)
        return R.sum() + 0.5 * T.sum()

    thickness_nm = jnp.array([120.0, 340.0, 180.0])
    print(jax.grad(loss)(thickness_nm))

The gradient w.r.t. the ``data`` table follows the same pattern: replace the n and k rows,
then differentiate with respect to them. This is the route tracked in
`#50 <https://github.com/bahremsd/tmmax/issues/50>`_:

.. code-block:: python

    def loss_nk(nk):
        replaced = data.at[:, 1:, :].set(nk)
        R, T = vectorized_coh_tmm(replaced, distribution, thickness_nm * 1e-9, wavelengths, angles, polarization)
        return R.sum() + 0.5 * T.sum()

    print(jax.grad(loss_nk)(data[:, 1:, :]).shape)

Incoherent stacks are differentiated through :func:`tmmax.tmm.tmm` with ``coherency_list``.

What does not work
------------------

``jax.jit(tmm)`` is the documented legacy limit. ``tmm()`` validates its arguments with
concrete value checks, so a traced ``thickness_list`` cannot be used:

.. code-block:: python

    import jax
    import jax.numpy as jnp
    from tmmax.tmm import tmm

    wavelengths = jnp.array([500e-9, 550e-9, 600e-9])
    angles = jnp.array([0.0, 0.3])
    thickness_nm = jnp.array([120.0, 340.0, 180.0])
    try:
        jax.jit(lambda d: tmm(["Air", "TiO2", "SiO2", "TiO2", "Air"], d, wavelengths, angles))(thickness_nm * 1e-9)
    except Exception as error:
        print(type(error).__name__)

Use the vectorized kernels (``vectorized_coh_tmm``) when you need ``jit`` today.

64-bit precision
----------------

Set ``JAX_ENABLE_X64=1`` for the whole process before any array is created:

.. code-block:: bash

    JAX_ENABLE_X64=1 python your_script.py

or, once at the top of a fresh process:

.. code-block:: python

    import jax
    jax.config.update("jax_enable_x64", True)

Do not toggle the flag after the first computation: cached compilations keep the old
dtype. 64-bit support is tracked in `#48 <https://github.com/bahremsd/tmmax/issues/48>`_.

Angle gradients and the branch cut
----------------------------------

Thickness, ``data`` and wavelength gradients match central finite differences within the
tolerance tiers. The angle gradient is not reliable at the ``arcsin`` branch cut: at
exactly the critical angle it is infinite, at exactly 90 degrees it is ``NaN``, and above the
critical angle with a lossless exit it can have the wrong sign. This is the known bug
``angle_grad_branch_cut``. Check angle derivatives in these regimes with a central
finite difference, and see the `known issues page <../known_issues.html#gradients-at-the-critical-angle-and-at-90-degrees>`_
for the measured numbers and workarounds.

.. include:: ../_includes/precision_advice.rst
