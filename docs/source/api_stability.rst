API stability
=============

The following names are part of the public API of tmmax since version 1. Their module path,
name, argument names and order, defaults, return container, shapes and default
dtype are kept stable as stated in :doc:`policy`. This list is maintained by hand
until it is generated from the TEST-02 API snapshot; the :doc:`policy` page covers every
existing public function.

The machine form of this policy is the frozen snapshot ``tests/api/public_api_v1.json``
checked by ``tests/api/test_public_api.py``.

tmmax (package root)
--------------------
- show_versions

tmm
---
- calculate_reflectance_from_coeff
- calculate_transmittace_from_coeff
- coh_cascaded_matrix_multiplication
- compute_first_layer_matrix_coherent
- compute_first_layer_matrix_incoherent
- compute_inc_layer_pass
- compute_kz
- compute_layer_angles
- compute_r_t_magnitudes_incoh
- compute_rt
- create_data
- create_nk_list
- find_coh_and_incoh_indices
- incoh_cascaded_matrix_multiplication
- material_distribution_to_set
- tmm
- tmm_coh
- tmm_coh_single_wl_angle_point
- tmm_coh_single_wl_angle_point_jit
- tmm_incoh_single_wl_angle_point
- vectorized_coh_tmm
- vectorized_incoh_tmm

angle
-----
- compute_layer_angles
- compute_layer_angles_p_pol
- compute_layer_angles_s_pol
- is_forward_if_bigger_than_eps_p_pol
- is_forward_if_smaller_than_eps_p_pol
- is_forward_if_smaller_than_eps_s_pol
- is_propagating_wave_p_pol
- is_propagating_wave_s_pol
- return_unchanged_theta
- update_theta_arr_incoming
- update_theta_arr_outgoing

wavevector
----------
- compute_inc_layer_pass
- compute_kz

fresnel
-------
- fresnel_p
- fresnel_s

reflect_transmit
----------------
- calculate_reflectance_from_coeff
- calculate_transmittace_from_coeff
- calculate_transmittace_from_coeff_p_pol
- calculate_transmittace_from_coeff_s_pol
- coh_cascaded_matrix_multiplication
- compute_coh_r_t_magnitudes_incoh_film
- compute_incoh_r_t_magnitudes_incoh_film
- compute_r_t_magnitudes_incoh
- compute_rt
- compute_rt_at_interface_p
- compute_rt_at_interface_s
- fresnel_p
- fresnel_s
- polarization_based_rt_selection
- vectorized_rt_p_pol
- vectorized_rt_s_pol

cascaded_matmul
---------------
- coh_cascaded_matrix_multiplication
- coh_matmul
- compute_first_layer_matrix_coherent
- compute_first_layer_matrix_incoherent
- incoh_cascaded_matrix_multiplication
- incoh_matmul

data
----
- add_material_to_nk_database
- calculate_chromatic_dispersion
- common_wavelength_band
- create_data
- create_nk_list
- get_max_absorption_wavelength
- interpolate_1d
- interpolate_nk
- load_nk_data_csv
- load_nk_data_numpy
- material_distribution_to_set
- nk_data_dir
- prepare_material_data
- repeat_last_element
- visualize_material_properties

analysis
--------
- generate_random_deviated_thicknesses
- thickness_sensitivity

plots
-----
- plot_layer_distribution
- plot_material_and_thicknesses
