# Examples

45 notebooks, each about one question. Most end with a check against a formula or an independent calculation. Open them in Jupyter, or click the
Colab badge at the top of a notebook. They hold no stored pictures; the [gallery](https://tmmax.readthedocs.io/en/latest/examples/index.html) shows them with all results.

These files are copies of `docs/source/examples`. Change them there and run `python docs/tools/build_examples.py`.

## Start here

| notebook | what it shows |
|---|---|
| [differentiable_thin_film_in_50_lines](differentiable_thin_film_in_50_lines.ipynb) | Design and fit with one gradient |
| [stack_explorer](stack_explorer.ipynb) | Sliders for layers, materials and angle (Jupyter or Colab) |
| [performance](performance.ipynb) | Compilation, loops, shapes |

## First steps (tmm() of version 1.0)

| notebook | what it shows |
|---|---|
| [materials_plot_n_and_k](materials_plot_n_and_k.ipynb) | All 71 data sets in pictures |
| [materials_add_your_own](materials_add_your_own.ipynb) | Add your own n and k to the database |
| [antireflection_w_coating](antireflection_w_coating.ipynb) | Two layers on glass for s- and p-polarized light |
| [quarter_wave_mirror](quarter_wave_mirror.ipynb) | Seven layers that reflect about 95 % |
| [tolerance_thickness_sensitivity](tolerance_thickness_sensitivity.ipynb) | Random errors of the thicknesses |
| [coherent_vs_incoherent_thick_substrate](coherent_vs_incoherent_thick_substrate.ipynb) | Fringes of a thick substrate, and how to average them |

## Materials

| notebook | what it shows |
|---|---|
| [materials_choose_dataset](materials_choose_dataset.ipynb) | Two tables of one metal and what they change |
| [materials_old_vs_new_names](materials_old_vs_new_names.ipynb) | Names of version 1.0 and the named data sets |
| [materials_constant_notch](materials_constant_notch.ipynb) | A notch filter from plain numbers (#45) |
| [materials_refractiveindex_info](materials_refractiveindex_info.ipynb) | Pages of refractiveindex.info, offline |
| [materials_model_fit](materials_model_fit.ipynb) | Gradients with respect to n and k; a Cauchy fit (#50) |

## Solar cells and fields

| notebook | what it shows |
|---|---|
| [pv_perovskite_on_glass](pv_perovskite_on_glass.ipynb) | Photocurrent and losses of a perovskite cell |
| [pv_perovskite_silicon_tandem](pv_perovskite_silicon_tandem.ipynb) | Current matching in a tandem cell |
| [laser_mirror_standing_wave](laser_mirror_standing_wave.ipynb) | The electric field in a laser mirror |

## Ellipsometry

| notebook | what it shows |
|---|---|
| [ellipsometry_01_oxide_on_si](ellipsometry_01_oxide_on_si.ipynb) | Psi and Delta of an oxide on silicon |
| [ellipsometry_02_cauchy_film_fit](ellipsometry_02_cauchy_film_fit.ipynb) | Fit of a transparent film with error bars |
| [ellipsometry_03_total_reflection_and_plasmons](ellipsometry_03_total_reflection_and_plasmons.ipynb) | Total internal reflection and plasmons |
| [ellipsometry_04_nk_from_transmission](ellipsometry_04_nk_from_transmission.ipynb) | n and k of an absorbing film (#50) |

## Ultrafast optics

| notebook | what it shows |
|---|---|
| [ultrafast_chirped_mirror_gdd](ultrafast_chirped_mirror_gdd.ipynb) | Group delay dispersion of a chirped mirror |
| [ultrafast_dispersion_budget](ultrafast_dispersion_budget.ipynb) | Glass, bounces and the pulse at the end |
| [ultrafast_gdd_design](ultrafast_gdd_design.ipynb) | Design for a given GDD |

## Production and measurement

| notebook | what it shows |
|---|---|
| [tolerance_laser_mirror](tolerance_laser_mirror.ipynb) | Monte-Carlo tolerances of a mirror |
| [tolerance_ar_coating](tolerance_ar_coating.ipynb) | Which layer matters most, and the yield |
| [filter_converging_beam](filter_converging_beam.ipynb) | A narrow filter in a cone of light (#8) |
| [spectrophotometer_measurement](spectrophotometer_measurement.ipynb) | What an instrument measures on coated glass (#42) |

## Colour

| notebook | what it shows |
|---|---|
| [colour_01_ar_coating_vs_angle](colour_01_ar_coating_vs_angle.ipynb) | Colour of an anti-reflection coating and the angle |
| [colour_02_oxide_on_silicon_chart](colour_02_oxide_on_silicon_chart.ipynb) | Colour chart of oxide on silicon |
| [colour_03_sensitivity_ellipsoid](colour_03_sensitivity_ellipsoid.ipynb) | Colour tolerances |
| [colour_04_hit_a_target_colour](colour_04_hit_a_target_colour.ipynb) | A target colour by gradients |

## Special layers

| notebook | what it shows |
|---|---|
| [graphene_optical_contrast](graphene_optical_contrast.ipynb) | Why graphene is visible |
| [roughness_scatter_loss](roughness_scatter_loss.ipynb) | Scatter loss of rough interfaces |
| [graded_ar_coating](graded_ar_coating.ipynb) | A graded anti-reflection coating |
| [gain_fabry_perot](gain_fabry_perot.ipynb) | A slab with gain and its laser threshold |

## Plasmonics and heat

| notebook | what it shows |
|---|---|
| [surface_plasmon_sensor](surface_plasmon_sensor.ipynb) | A surface plasmon sensor |
| [infrared_atr_germanium](infrared_atr_germanium.ipynb) | Infrared spectroscopy with a germanium crystal |
| [radiative_cooler](radiative_cooler.ipynb) | Cooling below the air temperature |

## Experimental modules

| notebook | what it shows |
|---|---|
| [waveguide_modes](waveguide_modes.ipynb) | Guided modes of a film |
| [omnidirectional_bragg_mirror](omnidirectional_bragg_mirror.ipynb) | Band structure and omnidirectional mirrors |
| [tamm_plasmon_and_bloch_waves](tamm_plasmon_and_bloch_waves.ipynb) | Tamm plasmons and Bloch surface waves |
| [oled_outcoupling](oled_outcoupling.ipynb) | Where the light of an OLED goes |
| [near_field_heat_transfer](near_field_heat_transfer.ipynb) | Heat across a nanometre gap |
| [accuracy_of_specialist_solvers](accuracy_of_specialist_solvers.ipynb) | Accuracy of the anisotropic, X-ray and graded solvers |
