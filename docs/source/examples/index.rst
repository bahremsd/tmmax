Examples
========

Every page is a notebook that runs in the tests of the library. Each one ends with a check against a formula or an independent calculation, and opens in
Google Colab from its badge.

Start here
----------

.. list-table::
   :widths: 40 60

   * - :doc:`differentiable_thin_film_in_50_lines`
     - Design and fit with one gradient
   * - :doc:`stack_explorer`
     - Sliders for layers, materials and angle (Jupyter or Colab)
   * - :doc:`performance`
     - Compilation, loops, shapes

.. toctree::
   :hidden:

   differentiable_thin_film_in_50_lines
   stack_explorer
   performance

First steps (tmm() of version 1.0)
----------------------------------

.. list-table::
   :widths: 40 60

   * - :doc:`materials_plot_n_and_k`
     - All 71 data sets in pictures
   * - :doc:`materials_add_your_own`
     - Add your own n and k to the database
   * - :doc:`antireflection_w_coating`
     - Two layers on glass for s- and p-polarized light
   * - :doc:`quarter_wave_mirror`
     - Seven layers that reflect about 95 %
   * - :doc:`tolerance_thickness_sensitivity`
     - Random errors of the thicknesses
   * - :doc:`coherent_vs_incoherent_thick_substrate`
     - Fringes of a thick substrate, and how to average them

.. toctree::
   :hidden:

   materials_plot_n_and_k
   materials_add_your_own
   antireflection_w_coating
   quarter_wave_mirror
   tolerance_thickness_sensitivity
   coherent_vs_incoherent_thick_substrate

Materials
---------

.. list-table::
   :widths: 40 60

   * - :doc:`materials_choose_dataset`
     - Two tables of one metal and what they change
   * - :doc:`materials_old_vs_new_names`
     - Names of version 1.0 and the named data sets
   * - :doc:`materials_constant_notch`
     - A notch filter from plain numbers (#45)
   * - :doc:`materials_refractiveindex_info`
     - Pages of refractiveindex.info, offline
   * - :doc:`materials_model_fit`
     - Gradients with respect to n and k; a Cauchy fit (#50)

.. toctree::
   :hidden:

   materials_choose_dataset
   materials_old_vs_new_names
   materials_constant_notch
   materials_refractiveindex_info
   materials_model_fit

Solar cells and fields
----------------------

.. list-table::
   :widths: 40 60

   * - :doc:`pv_perovskite_on_glass`
     - Photocurrent and losses of a perovskite cell
   * - :doc:`pv_perovskite_silicon_tandem`
     - Current matching in a tandem cell
   * - :doc:`laser_mirror_standing_wave`
     - The electric field in a laser mirror

.. toctree::
   :hidden:

   pv_perovskite_on_glass
   pv_perovskite_silicon_tandem
   laser_mirror_standing_wave

Ellipsometry
------------

.. list-table::
   :widths: 40 60

   * - :doc:`ellipsometry_01_oxide_on_si`
     - Psi and Delta of an oxide on silicon
   * - :doc:`ellipsometry_02_cauchy_film_fit`
     - Fit of a transparent film with error bars
   * - :doc:`ellipsometry_03_total_reflection_and_plasmons`
     - Total internal reflection and plasmons
   * - :doc:`ellipsometry_04_nk_from_transmission`
     - n and k of an absorbing film (#50)

.. toctree::
   :hidden:

   ellipsometry_01_oxide_on_si
   ellipsometry_02_cauchy_film_fit
   ellipsometry_03_total_reflection_and_plasmons
   ellipsometry_04_nk_from_transmission

Ultrafast optics
----------------

.. list-table::
   :widths: 40 60

   * - :doc:`ultrafast_chirped_mirror_gdd`
     - Group delay dispersion of a chirped mirror
   * - :doc:`ultrafast_dispersion_budget`
     - Glass, bounces and the pulse at the end
   * - :doc:`ultrafast_gdd_design`
     - Design for a given GDD

.. toctree::
   :hidden:

   ultrafast_chirped_mirror_gdd
   ultrafast_dispersion_budget
   ultrafast_gdd_design

Production and measurement
--------------------------

.. list-table::
   :widths: 40 60

   * - :doc:`tolerance_laser_mirror`
     - Monte-Carlo tolerances of a mirror
   * - :doc:`tolerance_ar_coating`
     - Which layer matters most, and the yield
   * - :doc:`filter_converging_beam`
     - A narrow filter in a cone of light (#8)
   * - :doc:`spectrophotometer_measurement`
     - What an instrument measures on coated glass (#42)

.. toctree::
   :hidden:

   tolerance_laser_mirror
   tolerance_ar_coating
   filter_converging_beam
   spectrophotometer_measurement

Colour
------

.. list-table::
   :widths: 40 60

   * - :doc:`colour_01_ar_coating_vs_angle`
     - Colour of an anti-reflection coating and the angle
   * - :doc:`colour_02_oxide_on_silicon_chart`
     - Colour chart of oxide on silicon
   * - :doc:`colour_03_sensitivity_ellipsoid`
     - Colour tolerances
   * - :doc:`colour_04_hit_a_target_colour`
     - A target colour by gradients

.. toctree::
   :hidden:

   colour_01_ar_coating_vs_angle
   colour_02_oxide_on_silicon_chart
   colour_03_sensitivity_ellipsoid
   colour_04_hit_a_target_colour

Special layers
--------------

.. list-table::
   :widths: 40 60

   * - :doc:`graphene_optical_contrast`
     - Why graphene is visible
   * - :doc:`roughness_scatter_loss`
     - Scatter loss of rough interfaces
   * - :doc:`graded_ar_coating`
     - A graded anti-reflection coating
   * - :doc:`gain_fabry_perot`
     - A slab with gain and its laser threshold

.. toctree::
   :hidden:

   graphene_optical_contrast
   roughness_scatter_loss
   graded_ar_coating
   gain_fabry_perot

Plasmonics and heat
-------------------

.. list-table::
   :widths: 40 60

   * - :doc:`surface_plasmon_sensor`
     - A surface plasmon sensor
   * - :doc:`infrared_atr_germanium`
     - Infrared spectroscopy with a germanium crystal
   * - :doc:`radiative_cooler`
     - Cooling below the air temperature

.. toctree::
   :hidden:

   surface_plasmon_sensor
   infrared_atr_germanium
   radiative_cooler

Experimental modules
--------------------

.. list-table::
   :widths: 40 60

   * - :doc:`waveguide_modes`
     - Guided modes of a film
   * - :doc:`omnidirectional_bragg_mirror`
     - Band structure and omnidirectional mirrors
   * - :doc:`tamm_plasmon_and_bloch_waves`
     - Tamm plasmons and Bloch surface waves
   * - :doc:`oled_outcoupling`
     - Where the light of an OLED goes
   * - :doc:`near_field_heat_transfer`
     - Heat across a nanometre gap
   * - :doc:`accuracy_of_specialist_solvers`
     - Accuracy of the anisotropic, X-ray and graded solvers

.. toctree::
   :hidden:

   waveguide_modes
   omnidirectional_bragg_mirror
   tamm_plasmon_and_bloch_waves
   oled_outcoupling
   near_field_heat_transfer
   accuracy_of_specialist_solvers

How to add an example
---------------------

See :doc:`../contributing` ("How to add an example").
