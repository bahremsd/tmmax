# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--
Sections in order: Added, Changed, Deprecated, Removed, Fixed, Changed results.

Entry format for "Changed results":

- <golden case id>: <what> before 0.959 -> after 0.993 (reference 0.993, source: oracle)

A golden case with fixed_in equal to the release that the current __version__ heads for
(for example 2.1.0 while __version__ is 2.1.0.dev0) is satisfied by the [Unreleased]
section below. Any other fixed_in needs its own "## [X.Y.Z]" section, and the case id
must be on a line that contains "->".
-->

## [Unreleased]

## [2.0.0] - 2027-01-02

The first release after 1.1.4. **Everyone who installed 1.1.4 from PyPI should upgrade: that package gives wrong results for stacks of two or more layers (#44, #45, #53).**

Highlights:

- `tmmax.make_stack` and `tmmax.spectrum`: one call for R, T, A, r and t, in single or double precision, stable for very thick stacks, with gradients for thicknesses and for n and k (#48, #50).
- Fields and absorption inside the layers (#5, #6, #7), solar cells (#46), ellipsometry (#3), colour (#2, #4, #13), short pulses (#17), cones and real instruments (#8), coating design, fitting, production errors (#18), plasmonics, thermal emission and more.
- 36 new data sets with their sources (#10), and pages of refractiveindex.info by name (#41).
- Measured accuracy up to 1000 layers (#43), 45 example notebooks (#42), a command line (#9) and a guide for coding agents.

Upgrading: Python 3.11 or newer is needed. `tmmax.tmm.tmm` and all other functions of version 1 keep their names and arguments. Their numbers change only where they were wrong: see "Changed results".

### Added

- `tmmax.materials.validate` (MAT-01) checks material tables with NumPy and the standard library only: unsorted/duplicate wavelengths, non-finite values, non-positive `n`, negative `k` (an error beyond the `1e-12` noise floor unless `allow_gain=True`), suspicious wavelength units, neighbour jumps (`|dn|/n > 0.1` or `|dlog10 k| > 1`), a range that differs from the provenance, and a CSV that differs from the NPY beyond `rtol=1e-6`. `python -m tmmax.materials.validate <folder>` is the contributor check. `tmmax/nk_data/provenance.json` records the source, DOI/URL, licence ("unknown" until verified), method, range, point count, dtype, SHA-256, flags and accepted jumps for all 35 materials. No data file changed.
- `tmm(..., out_of_range=...)` (keyword-only) makes wavelengths outside a material table visible: the default `None` keeps the clamped numbers and warns once per material and calling line, `"clamp"` is silent, `"error"` raises `ValueError` before the solver and `"nan"` masks only the outside wavelength columns. A wavelength exactly at a table end is inside. Running with `-W error` turns the new warning into an exception. `interpolate_nk(..., out_of_range="linear"|"clamp"|"nan")` keeps its linear extrapolation by default; `tmmax.materials.range_check` adds `check_range()` and `common_wavelength_range()`, and `common_wavelength_band`'s docstring now states micrometres.
- `tmmax.show_versions()` reports the tmmax version, install path and commit, Python, NumPy and the JAX backend and devices for bug reports (INFRA-03). `import tmmax` stays JAX-free.
- `tmm()` and `thickness_sensitivity()` accept the keyword-only `incoherent=` (True = incoherent). `coherency_list` is unchanged.
- `tmm()` accepts NumPy arrays and Python lists for `thickness_list`, `wavelength_arr` and `angle_of_incidences`; JAX arrays keep the same path and results (API-02).
- `tmmax.compat.tmm` (COMPAT-01): a Byrnes `tmm` 0.2.0 compatible edge layer with `coh_tmm`, `coh_tmm_reverse`, `unpolarized_RT` and `inc_tmm` returning `R` and `T`. Same names, argument order and units (any common length unit, `th_0` in radians); results echo the original inputs. Byrnes-only keys raise a `KeyError` naming the phase-2 release (tmmax 1.5). Float32 warns once per process; `JAX_ENABLE_X64=1` gives float64 agreement.
- `docs/source/examples/coherent_vs_incoherent_thick_substrate.ipynb` (DOC-04): the #42 example, a 120 nm TiO2 film on a 500 µm Sc2O3 substrate compared all-coherent, with the substrate incoherent (`incoherent=[False, True]`), and against Byrnes `tmm` 0.2.0 `inc_tmm` to 1e-10 in x64; it shows the coherent fringes, the fringe-free incoherent curve, the fringe average and the single-pass power `P`. The docs extra pins `tmm==0.2.0` for it, and the example is in the gallery with a `P`/energy/fringe-average assert.
- Package layers (CORE-01): `tmmax.core`, `tmmax.materials`, `tmmax.stack` and `tmmax.experimental` beside the frozen legacy modules, checked by `lint-imports`; the rules are in `docs/source/dev/extension_contract.rst`. `import tmmax` stays JAX-free.
- `tmmax.core` result types (CORE-02): `CoreResult`, `LayerAmplitudes`, `PolPair`, `absorptance()`, `unpolarized()`; a static `outputs=` frozenset selects the optional fields.
- `tmmax.core.kz` (CORE-03): the core works with `xi = n0 sin(theta0)` and `q = sqrt(eps - xi^2)`, one gain-aware branch rule and no `arcsin`. The legacy path keeps its explicit tolerance and its bits.
- Pluggable interface coefficients (CORE-04): a static `interface_fn` with traced `interface_params`; Fresnel in q-form is the default.
- `tmmax.core.coherent()` (CORE-05): one stable substrate-to-top kernel with complex `r`, `t` and back-side outputs. It never forms a growing exponential, so opaque and evanescent layers stay finite. Agrees with Byrnes `tmm` 0.2.0 to 1e-12 in float64.
- Static `polarization` in the core (CORE-06): `"s"`, `"p"`, `"both"` (a `PolPair`, one compiled pass) and `"u"` (averaged powers).
- Per-layer amplitudes, `gamma` and back-side outputs of the core (CORE-07), all bounded for thick absorbers; `tmmax.compat.convert.to_byrnes_vw()` converts them.
- Grid and paired layouts, `chunk_size=` and `estimate_memory()` in `tmmax.core.batch` (CORE-09).
- Materials as immutable pytrees (MAT-04): `Constant`, `Tabulated`, pure `nk()` and `resolve_nk()`, `tmmax.units`, and `tmmax.io.load_builtin()`. The built-in tables give the same bits as `create_nk_list`.
- `tmmax.make_stack()` and the immutable `Stack` pytree (API-03): layers are names, numbers or materials, and swapping the layout does not recompile.
- `tmmax.spectrum()` (API-04): pure `R, T, A, r, t` on an angle x wavelength grid (or on pairs), for `"s"`, `"p"`, `"both"` and `"u"`, usable under `jit`, `vmap` and `grad`.
- `tmmax.tabulate()` (API-05) evaluates the materials of a `Stack` once on a fixed wavelength grid.
- `tmmax.validate` (API-06): `check_inputs()` with unit hints and close-match suggestions, `UnknownMaterialError`, and `checked()` for checks inside `jit`.
- User materials (MAT-05): `constant()`, `from_arrays()`, `tmmax.io.from_file()`, `save_user_material()`, `load_material()` and `open_library()`. `tmm()` finds user materials by name; `add_material_to_nk_database()` accepts a keyword-only `database=`.
- `tmmax.thick_substrate()` (INC-02): a coated thick substrate with an optional number of reflection orders.
- Partly coherent stacks in the new API (INC-03): any `incoherent=` pattern, jittable and differentiable, no overflow in opaque layers, with the power inside every incoherent layer. Agrees with Byrnes `inc_tmm` to 1e-12 in float64.
- Dispersion models (MAT-06): `Cauchy`, `Sellmeier`, `DrudeLorentz`, `TaucLorentz` as differentiable materials, with `fused_silica_malitson1965()` and `bk7_schott()` presets. The Tauc-Lorentz real part is checked against a numeric Kramers-Kronig integral.
- `tmmax.spectra` (SPEC-01): packaged ASTM G173-03 `am15g()`, `am15d()` and `g173_extraterrestrial()`, `photon_flux()`, `scale_spectrum()` and `tmmax.io.load_spectrum()` for your own files.
- Exact spectral integration (SPEC-02): `make_spectral_weights()` + `integrate()`, and `check_grid()` / `recommended_step()` that warn when a wavelength grid is too coarse for the fringes of a stack.
- `tmmax.fields.layer_absorption()` (FLD-01, #5): exact absorbed power per layer with `R + T + sum A = 1`, from the closed-form depth integral, so weak absorption keeps its precision in float32.
- `superstrate_absorption()` (FLD-02): layer absorption behind one thick incoherent glass, with an optional number of round trips.
- `field_profile()` and `resample_profile()` (FLD-04, #7): `|E|^2`, field components, `S_z`, `S_x` and `a(z)` at both faces of every layer or on any depth grid.
- `absorption_coefficients()` and `integrate_absorption()` (FLD-05): exact depth integrals of the absorbed power without sampling.
- Layer absorption and field profiles for any pattern of incoherent layers (FLD-06), checked against Byrnes `inc_absorp_in_each_layer`.
- Laser-coating tools (FLD-07): interface fields, exact peak `|E|^2` per layer and an objective term `lidt_term()`.
- `tmmax.optim` parameters (OPT-01): `Param`, `make_space()` with bounds, scaling, linked and fixed values, and one `OptResult` type.
- `lm_fit()`, `levenberg_marquardt()`, `covariance()` and `confidence_interval()` (OPT-02), checked against the NIST StRD certified values and `scipy.optimize.curve_fit`.
- `multistart()`, `grid_scan()` and `random_starts()` (OPT-03) for multi-modal thickness fits.
- Optional adapters to optax, SciPy, optimistix and evosax (OPT-04) behind the extras `[fit]` and `[fit-scipy]`; none is a dependency.
- Objective `Term`s, smooth reductions and `union_grid()` (OPT-05).
- `differential_evolution()` with quasi-opposite start and `memetic()` with a gradient polish (OPT-06).
- `tmmax.pv` (PV-01, #46): `short_circuit_current()`, `photon_weights()` and the pure kernel `jsc()`.
- `current_loss_breakdown()` (PV-02): reflection, transmission, parasitic, collected and uncollected current that add up to the available current.
- `generation_rate()` (PV-03): `G(z)` from the exact absorption profile, in wavelength chunks.
- EQE, IQE and closed-form collection models (PV-04): constant, step, exponential, exciton diffusion and tabulated.
- Tandem cells (PV-06): `subcell_currents()`, `two_terminal_current()` with a soft minimum, `current_mismatch()`.
- `jsc_term()` and `tandem_term()` (PV-08): photocurrent objectives of the free thicknesses that do not recompile for new data.
- `responsivity()`, `spectral_peak()`, `selectivity()`, `max_photocurrent()` and `lambertian_absorptance()` (PV-09).
- Export of generation profiles, layer absorption and angular lookup tables (PV-10).
- `tmmax.pv` and `tmmax.fields` are stable paths (PV-05); `tmmax.experimental.pv` and `.fields` are aliases.
- Smooth material tables (MAT-11): `make_tabulated(interp="pchip"|"cubic", space="energy", log_k=...)`, `smooth_material()` and `check_smooth_for_derivatives()`, which says when phase derivatives of a table cannot be trusted. The default stays linear.
- `tmmax.measurement` (MEAS-01, #8): convergent, tilted, diffuse and Gaussian beams as exact weighted sums, with `cone_average()` and f-number helpers.
- Finite slit width (MEAS-02): `slit_quadrature()` and `bandwidth_average()` for triangular, rectangular and Gaussian slits.
- Partially polarized light and detector polarization sensitivity (MEAS-03).
- Partially coherent layers (INC-04): `phase_averaged_spectrum()` with the spread from bandwidth or roughness.
- `Measurement` and `measure()` (MEAS-04) combine cone, slit, polarization and thick substrate in one solver call; presets for common instruments.
- `tmmax.ellipsometry` (ELL-01, #3): `evaluate()` gives Psi, Delta, N, C, S and rho in reflection and transmission; conversions to Byrnes' convention.
- `pseudo_dielectric()`, Mueller matrices and depolarization index (ELL-02).
- Ellipsometry tests against Byrnes, pyElli (frozen numbers) and closed forms (ELL-03).
- Ellipsometry of stacks with thick layers (ELL-05): `evaluate_incoherent()` with depolarization and a traced `backside_fraction`.
- Averaging wrappers for ellipsometry (ELL-06) with fittable widths.
- Rotating-analyser view of N, C, S (ELL-07): `reported_psi_delta()`, `rae_fourier()`.
- `tmmax.io.Measurement` with `read_csv()` and `write_csv()` (FIT-03): units come from the file header.
- `tmmax.io.read_ellipsometer()` for WVASE, CompleteEASE and Horiba text exports (FIT-07), tested with synthetic files only.
- Fit reports with standard errors, correlations, warnings, AIC and BIC (FIT-02); ellipsometry MSE.
- `film_on_substrate()` and the envelope method `swanepoel()` as a start value (FIT-04).
- `pointwise_nk()` (FIT-05) solves for n and k wavelength by wavelength, with error bars and a smooth second stage.
- `global_fit()` (FIT-06) shares parameters between samples, angles and techniques.
- `fft_thickness()` and `refine_thickness()` for micrometre films (FIT-08).
- `fit_batch()` and `fit_sequence()` for wafer maps and growth runs (FIT-09).
- `predicted_uncertainty()` and `select_measurements()` (FIT-10): error bars before the measurement.
- `tmmax.fit` (FIT-01, #50): free and fixed thickness, dispersion parameters, free-form n and k, angle offset and scale, fitted with a pure-JAX solver.
- `tmmax.ultrafast` (UF-01): exact GD, GDD, TOD and FOD of any complex amplitude by automatic differentiation.
- `ultrafast.dispersion()` (UF-02) for multilayers, with warnings about tables that have no curvature.
- `plate_phase()`, `material_dispersion()`, `combine()` and `bounces()` (UF-03).
- Closed forms for Gires-Tournois and quarter-wave mirrors, and tests against Byrnes (UF-04).
- Merit functions for GD, GDD and reflectance floors (UF-05).
- `angular_phase()` and `lateral_shift()` (UF-08).
- `method="taylor"` in `dispersion()` (UF-09) computes all orders in one sweep over the layers.
- `tmmax.batch` (PERF-05): `spectrum_batch()`, `batch_stacks()`, padding that changes no bit on a CPU (rounding only on a GPU) and `random_stacks()`.
- `tmmax.manufacturing` error models (MFG-02): independent, per-material, global and drifting errors, with their covariance.
- `monte_carlo()` for any observable (MFG-03) with running statistics and reproducible, nested samples.
- Thickness Jacobians, linear and second-order error propagation, layer ranking (MFG-04).
- `yield_estimate()` with confidence intervals and a differentiable `smooth_yield()` (MFG-05).
- Index offsets per material or layer, index gradients and errors of model parameters (MFG-06).
- `gdd_tolerance()` (UF-07): how much GD, GDD or TOD moves with production errors.
- Validation tests for error models, Monte Carlo against linear theory, and yield (MFG-07).
- CIE observers, illuminants and test colours with provenance (COL-01), from `colour-science` (BSD-3-Clause).
- Exact spectral weights for XYZ (COL-02): `make_colorimetric_weights()`, `spectrum_to_XYZ()`.
- CIELAB, CIELUV and the differences dE76, dE94, CMC and CIEDE2000 with finite gradients (COL-03).
- Screen colours for sRGB, Display P3, Adobe RGB and Rec. 2020 with a gamut flag (COL-04).
- `color_of()` and `color_report()` (COL-05): the colour of a coating in reflection or transmission, from both sides.
- Colour tests against published CIEDE2000 pairs, `colour-science` and Byrnes (COL-06).
- Colour against thickness, angle or a thickness map (COL-07).
- `angle_color_stability()` (COL-08).
- Colour sensitivity (COL-09, #4): Jacobian, error ellipse, Monte Carlo with yield, and worst case.
- Merit terms for a target colour, a hue window or a luminous reflectance (COL-10).
- Luminous, solar, UV and damage-weighted transmittance (COL-12).
- `tmmax.thermal` (THM-01): directional, hemispherical and band emissivity, with a check that the grid covers the radiation.
- Radiative-cooling heat balance and equilibrium temperature (THM-02).
- `tmmax.experimental.color` (COL-13): dominant wavelength, colour temperature, whiteness, metamerism and the colour rendering index.
- CIECAM16 with CAM16-UCS, and observer metamerism (COL-15).
- `tmmax.experimental.glazing` (COL-14): light and solar report of single and multiple glazing, EN 410 style, not certified.
- `tmmax.design` (DES-01, #45): formulas such as `(HL)^7 H` to a stack and back, with angle-tuned quarter waves.
- `spectral_target()`, `compile_targets()` and `merit()` (DES-02) for R, T, A, optical density, GD and GDD.
- `refine()` (DES-03) with L-BFGS-B, L-BFGS, Adam or least squares.
- `multistart()` and `consistency_curve()` (DES-04).
- Antireflection coatings, mirrors, edge and bandpass filters, polarizing cubes, chirped and Gires-Tournois mirrors (DES-05).
- `tmmax.design.PROBLEMS` (DES-06): benchmark problems as plain data.
- `Design` and pure topology operations (DES-07, #44): insert, merge, remove and reverse layers without recompiling.
- Needle optimisation by automatic differentiation (DES-08).
- `robust_refine()` (DES-09) minimises the expected merit after production errors.
- Gradual evolution, layer elimination and Pareto fronts (DES-11).
- `save_design()`, `load_design()`, layer tables and reports (DES-14).
- Migration table from katmer to `tmmax.design` (DES-10).
- ``tmmax.materials.kk_check``, ``make_kk_operator`` and ``cody_lorentz``.
- ``tmmax.materials.mixture`` and ``porous``: Bruggeman, Maxwell Garnett, Looyenga, Lorentz-Lorenz and linear mixing.
- ``ThermoOptic``, ``SchottThermal``, ``TempSellmeier``, ``temperature_series``, ``PhaseChange`` and ``at_temperature``.
- ``tmmax.profiles`` slices graded layers with an error estimate; ``composition_series`` interpolates alloys.
- ``tmmax.interlayers`` inserts effective-medium layers at an interface.
- ``tmmax.sheets``: conducting sheets and graphene as interface functions.
- ``core.rough_coefficients`` (Nevot-Croce and Debye-Waller) and ``tmmax.roughness``.
- ``tmmax.diagnostics`` reports points where a result cannot be trusted.
- ``tmmax.experimental.active``: linear gain below the laser threshold. Incoherent layers with gain now grow in the direction of travel.
- Python 3.11 or newer is required; ``scipy`` is an optional extra (``tmmax[fit-scipy]``), ``tmmax[rii]`` is new, and the developer tools are dependency groups.
- ``"ref.info-[main, SiO2, Malitson]"`` works as a material name in ``make_stack`` and in ``tmm()``: pinned release, local cache, offline use (``pip install tmmax[rii]``).
- 36 named materials (``Si_Green2008``, ``SiO2_Malitson1965``, ``Ag_Jiang2016``, ...) with source, licence and checksum; the old names are unchanged.
- Silicon, perovskites, ITO, ZnO, MoO3, organic absorber, metals and glass for solar cells among the named materials.
- ``tmmax.io.list_materials``, ``search``, ``describe``, ``suggest`` and ``export_material``.
- ``tmmax.plot`` with functions that take results, accept ``ax=`` and return ``(fig, ax)``; ``tmmax.plots`` keeps its two functions and their pictures.
- ``plot_layer_absorption``, ``plot_current_losses``, ``plot_field_profile``, ``plot_absorption_map`` and ``plot_generation``.
- Colour strips, maps, swatches and diagrams; Monte Carlo envelopes, sensitivity maps, rankings, histograms and thickness maps.
- ``find_coh_and_incoh_indices`` builds its plan in plain Python: same integers, no small JAX compilations. The 1.x incoherent kernel itself is unchanged because a compiled version changes the last bits.
- ``tmm(..., method="stable")`` solves the same call with the new core; ``docs/source/dev/legacy_map.rst`` says how every 1.x name is kept.
- ``tmmax.compat.tmm`` runs on the new core and returns every key of the original; ``ellips``, ``position_resolved``, ``absorp_in_each_layer``, ``inc_absorp_in_each_layer`` and the position helpers are new.
- ``tmmax.ellipsometry.pyelli``: read pyElli structures or use tmmax as a pyElli solver.
- ``tmmax.design``: ``equivalent_layer``, ``herpin_triplet``, ``qw_edges``; ``tmmax.core.characteristic``.
- ``tmmax.design``: ``rugate_profile``, ``discretize_profile``, ``index_to_fraction`` and ``fourier_synthesis``.
- ``tmmax.thermal``: ``solar_absorptance``, ``photothermal_efficiency``, ``tpv_metrics`` and ``lowe_normal_emissivity``.
- ``tmmax.manufacturing``: static, planetary and dome holders, ``spatial_map``, ``feature_wavelength_map`` and uniformity numbers.
- ``simulate_deposition`` and ``fabricated_response``: thickness maps of every layer and the spectrum of the finished part.
- ``monitoring_curve``, ``monitoring_chart`` and turning points of an optical monitor.
- ``simulate_runs`` stops every layer by its monitor signal; ``self_compensation_ratio`` compares with independent errors.
- ``thermal_stack``, ``center_wavelength_shift``, ``PorousFilm`` and ``apply_environment``.
- ``tmmax.experimental.manufacturing``: runs that are stopped by a whole spectrum.
- ``tmmax.fit.reverse_engineer`` finds the produced thicknesses from R, T, A, GD or GDD; ``tmmax.design.reoptimize_remaining`` repairs the rest of the coating.
- ``tmmax.plasmonics``: position, width and sensitivity of the resonance, prism angles; ``tmmax.roots``.
- ``tmmax.experimental.modes``: Bloch phase, stop bands, omnidirectional mirrors and Bloch admittance (MODE-03)
- ``find_modes``, ``refine_mode`` and ``count_modes`` for guided and leaky modes, differentiable (MODE-04)
- Mode profiles, confinement factor, group index, propagation length and dispersion maps with `tmmax.plot.plot_dispersion_map` (MODE-05)
- Tamm plasmon condition, Bloch surface wave scan and attenuated total reflection helpers (MODE-06)
- ``tmmax.experimental.active.lasing_threshold`` finds gain and wavelength of the lasing threshold (ADV-07)
- ``tmmax.experimental.emission``: Purcell factors and dissipation spectrum of a dipole in a stack (EMIT-01)
- OLED power channels, far-field pattern and outcoupling efficiency (EMIT-02)
- ``tmmax.experimental.xrr``: reflectivity from scattering length densities with roughness (XRR-01)
- Resolution, footprint, data reader and fit for X-ray and neutron reflectivity (XRR-02)
- ``tmmax.experimental.pulse``: pulses in time, grating and prism pairs, pulse quality (UF-10)
- ``tmmax.experimental.thermal``: radiative heat transfer across nanometre gaps (THM-04)
- ``tmmax.experimental.materials_choice``: genetic, relaxed and flip-flop search over materials (DES-15)
- ``tmmax.experimental.aniso``: uniaxial and biaxial materials and permittivity tensors (ANI-01)
- ``rt_diagonal`` solves layers with axes along x, y and z with the 2x2 core (ANI-02)
- ``aniso_rt``: Jones matrices of anisotropic stacks with Berreman's 4x4 matrices (ANI-03)
- Birefringent half-spaces with sorted waves and power flows (ANI-04)
- Mueller matrices, generalized ellipsometric angles and circular polarization for anisotropic stacks (ANI-05)
- Scattering-matrix method for anisotropic stacks, stable for any thickness; it is the default (ANI-06)
- Director profiles, twisted nematic cells and cholesteric helices (ANI-07)
- Magneto-optic tensors, Kerr and Faraday rotation (ANI-08)
- Incoherent birefringent plates as Mueller matrices (ANI-09)
- Chiral (Pasteur) and bianisotropic layers in the 4x4 solver (ANI-10)
- Conventions page with numbered statements, each with a test, and a page with the equations (DOC-05)
- API reference for all modules; the documentation builds without warnings (DOC-06)
- New quickstart, a page that compares both APIs, and workshop notebooks 3 and 4 (DOC-07)
- Materials guide and five notebooks about data sets, names, constants, refractiveindex.info and fits (DOC-08)
- Migration guides from Byrnes tmm, tmm_fast and PyMoosh (COMPAT-03)
- Notebooks: perovskite cell on glass, perovskite/silicon tandem, standing wave in a laser mirror (PV-07)
- Four ellipsometry notebooks (ELL-04)
- Notebooks: chirped mirror, dispersion budget, GDD design (UF-06)
- Notebooks: tolerances of a mirror and an AR coating, filter in a cone, spectrophotometer (MFG-08)
- Four colour notebooks (COL-11)
- Notebooks: graphene, roughness, graded coating, gain (ADV-06)
- Eight notebooks on plasmonics, cooling, guided modes, OLEDs and near-field heat (MODE-02)
- Frozen results of PyMoosh and refnx, and a list of claims with their tests for the specialist modules (TEST-10)
- Notebook `stack_explorer` (APP-01): sliders for thickness, angle and materials with a compiled spectrum behind them; it also runs without `ipywidgets`.
- Stack files and a command line (APP-02): `tmmax.io.stackfile` reads and writes layer stacks as YAML, TOML or JSON with a published schema, and `tmmax run`, `validate`, `template` and `info` work on them from the shell.
- Notebook `differentiable_thin_film_in_50_lines` (COMM-04): the transfer-matrix method written from scratch, checked against `tmmax`, and differentiated.
- `tmmax-problems/` (COMM-06): a small separate package with reference problems for optimizers (Bragg mirror, antireflection coating, notch filter, antireflection coating of a solar cell), each with a fixed merit function and a reference value.
- Photovoltaics section in the documentation (DOC-09) with three interactive widgets that run in the browser from numbers computed by `tmmax`.
- Validation page for fields and photovoltaics (FLD-03) which names the test behind every statement; a test checks that the named tests exist.
- `tmmax.perf` (PERF-04, PERF-06): a persistent compilation cache, ahead-of-time compiled spectra, and padding of stacks to a few sizes so that a search over the number of layers compiles only a few programs.
- Notebook `performance` (PERF-06): where the time goes, when a program is compiled again, and how to avoid it.
- `tmmax.perf.sharded_spectrum()` (PERF-07) spreads the grid over several devices; `benchmarks/bench_deep_stacks.py` measures very deep stacks.
- The source distribution contains the tests and the license files and is tested in CI (INFRA-08).
- `ruff check` and `mypy tmmax` pass and run in CI (INFRA-07); unused imports and trailing whitespace are removed, without any change of behaviour.
- Benchmark suite (PERF-03): `benchmarks/suite.py`, `bench_competitors.py`, `compare.py` and `table.py` measure compile time, run time, memory and error apart and write the tables of the documentation; a workflow compares pull requests with the last result.
- Page `dev/core_gate` (CORE-08): the new core against the kernel of version 1.0 in time, memory and error. On two cores it is 1.6 to 21 times faster, and the gradient needs 0.6 times the memory.
- `spectrum(..., combine="associative")` (PERF-07) joins the layers in pairs instead of one after the other. On a graphics card (Tesla T4) it is 7 to 8 times faster at 100 layers and 30 to 45 times at 1000 layers; on a processor it gains nothing. The results agree up to rounding, and the default `"scan"` keeps its bits. Also in `tmmax.core.coherent` and `tmmax.core.incoherent`.
- A guide for coding agents such as Claude Code, Codex, Grok and Cursor: `tmmax/.agents/skills/tmmax` (an Agent Skill with rules, tested recipes, a table of all materials and a list of all functions), `tmmax guide` on the command line, `AGENTS.md` and `CLAUDE.md` for work on tmmax itself, and `llms.txt` and `llms-full.txt` next to the documentation.
- `tmmax.validate.check_inputs()` and `tmmax run` warn with `MaterialRangeWarning` when a material table does not cover the wavelengths, for example `"Si"` in the visible. `ColorRangeWarning` is a special case of it.

### Changed

- Docs: data advisories for bundled materials; no numbers changed.
- `create_data()` is much faster: the `(n, 3, max_N)` material table is built once on the host in NumPy and memoised by file identity (path, `st_mtime_ns`, `st_size`) and JAX dtype, so `tmm()` no longer pays about forty eager JAX calls per call. New `tmmax.data.clear_table_cache()` empties that cache; `add_material_to_nk_database()` calls it after a write. Results, shapes and dtype are bit-identical (same input, same output).
- `material_distribution_to_set()` returns materials in first-appearance order (`list(dict.fromkeys(...))`) instead of hash order, which changed with `PYTHONHASHSEED` between processes. R and T are unchanged; only the index values in its second return value change.
- `create_data()` (and so `tmm()`) now raises `FileNotFoundError` with the loader's friendly message for an unknown material name instead of NumPy's raw "No such file" text; a corrupt file now raises `IOError` (`OSError`). The exception type for a missing material is unchanged.
- `tmmax.core.batch.estimate_memory()` assumes 55 instead of 36 bytes per point and medium: XLA of JAX 0.12.2 needs about twice the temporary memory of JAX 0.12.0. `suggest_chunk_size()` and the batches of `tmmax.manufacturing.monte_carlo` become smaller.
- An unknown material name gets better suggestions: `"Au"` leads to `Au_JohnsonChristy1972` and `Au_Olmon2012_evap`, `"BK7"` to `NBK7_Schott`.

### Fixed

- PyPI 1.1.4 gave wrong R/T for coherent stacks with 2+ layers (#44) and wrote data transposed (#45). Please re-run.
- `plot_layer_distribution` no longer raises `AttributeError` with Matplotlib 3.9.0 and >= 3.11 (`matplotlib.cm.get_cmap` was removed in 3.9.0, restored in 3.9.1 and removed again in 3.11.0). Colours and output are unchanged (PLOT-01).
- `plot_layer_distribution` now uses the title "Layer distribution" instead of claiming to plot a field distribution (PLOT-01).
- x64 works (#48): `tmm()`, `tmm_coh()` and the incoherent path run with `jax_enable_x64=True`. Before: `TypeError` in `lax.scan` (complex64 carry vs complex128 body). `create_nk_list` is no longer cast to complex64.
- `tmmax.experimental.emission`: Purcell factors and OLED channels integrate on a path below the real axis, around the poles of guided modes and plasmons, and with nodes that remove the square roots at the light lines. Before, narrow modes cost up to 6e-5; now default quadrature, channels and a very fine rule agree to 1e-11. `EmissionQuadrature` has a new field `place`, and `emission_quadrature()` a new argument `detour_from`.
- `tmmax.color.delta_E2000`: exactly opposite hues (180 degrees apart) always take the branch of the published formula; rounding could flip it on a GPU (pair 14 of Sharma's table).
- The example `filter_converging_beam` needed more than 6 GB of memory; it now needs 1.5 GB and prints the same numbers.

### Internal

- `import tmmax.tmm` no longer imports matplotlib or pandas (about 1 s faster). The first call of a plotting or CSV function imports them. matplotlib and pandas are still required dependencies. The removed module attributes `tmmax.data.plt`, `tmmax.data.pd`, `tmmax.plots.plt` and `tmmax.plots.matplotlib` have no compatibility shim, and tests/, examples/ and docs/ do not use them (INFRA-05).
- Removed unreachable duplicate definitions; no public name or result changed.
- CI is one `ci.yml` with a Python 3.10/3.13/3.15 matrix plus oldest-dependency, x64, pinned-golden, macOS/Windows smoke and wheel-install jobs; `release-package.yml` is removed and Dependabot keeps the actions current.
- One executed notebook gallery (DOC-03): the originals of the examples live in `docs/source/examples/`, every example and workshop notebook starts with an "Open in Colab" badge and a small-grid switch (`TMMAX_DOCS_FAST=1`) and stores no outputs, and the four heat-map notebooks end with an assert cell. A new `notebooks` CI job runs them with `nbmake` on every pull request; the weekly docs job executes them at full grid through `nbsphinx_execute = "always"`. `tests/test_notebooks_lint.py` checks structure, badge URL, no outputs, the Colab guard around `pip` and the toctree entry. No library behaviour changes.
- Releases run from a `vX.Y.Z` tag: `release.yml` checks the tag, `__version__`, CHANGELOG and `CITATION.cff` with `tools/check_release.py`, builds and tests the distribution once, publishes to TestPyPI and PyPI with trusted publishing, and creates the GitHub release; `RELEASING.md` is the checklist (INFRA-02).

### Performance

- The coherent legacy kernels compute only the requested polarization. `tmm()` and `tmm_coh()` pass the `'s'`/`'p'` string as a static argument (one smaller program per polarization); `vectorized_coh_tmm` keeps its traced flag and uses one `lax.cond`. Results are bit-identical to master for s and p at N = 6 and 200 in float32 and x64.
- Local CPU probe, 200 layers on a 100 x 1000 angle x wavelength grid, s and p: steady-state speed-up 1.69x (s) and 1.70x (p); compile time 15.4-16.0 s -> 9.9 s.
- Documented behaviour changes: a polarization flag with more than one element now raises `TypeError` instead of returning NaN; a non-zero non-bool flag now selects p-polarization (0/1 and 0.0/1.0 behave as before); `tmm()` and `tmm_coh()` now compile one program per polarization, so total compile time for s plus p is about the same while each program is smaller.
- `create_data()` asks the disk once per built-in material instead of three times. On a slow network disk these questions were most of the time of a repeated call.

### Changed results

- Against the PyPI package 1.1.4 only (GitHub had the fix): README stack (Air/TiO2/SiO2/Si), normal incidence, 500/600/700 nm: the largest error of R 0.34 -> 1.6e-07.
- G8_scalar_pol: 0-d polarization flag (`jnp.array(False)`) before R = NaN, T = 0 -> after R = 0.09051275253295898, T = 0.9094874858856201, the same as the `[False]` flag (Byrnes tmm 0.2.0 ref R = 0.09051284, T = 0.90948716).
- tir_exit (FIX-02): TiO2 | SiO2 200 nm | Air, 30 deg, s, 600 nm: R 0.99304 -> 0.95897 (Byrnes tmm 0.2.0, 0.95897).
- tir_exit (FIX-02): SPR glass | Au 45 nm | water, 633 nm, p, 40-89 deg: max|dR| 0.88735 -> 2.45e-6; Byrnes sample6 (prism | Cr 5 nm | Au 30 nm | air): max|dR| 0.44860 -> 4.06e-6 (Byrnes tmm 0.2.0).
- tir_exit (FIX-02): G8_tir_s R 0.98795 -> 0.94563, T -8.37e-8 -> 0; G8_tir_p R 0.98511 -> 0.98337, T -1.07e-7 -> 0 (Byrnes tmm 0.2.0).
- grazing_90 (FIX-02): G7_grazing R 1.0 / 1.0 / 1.0 -> 1.0 / 1.0 / 1.0, T at float32(pi/2) -2.38e-7 / -1.11e-7 / -3.53e-8 -> 0 exactly (Byrnes tmm 0.2.0).
- Incoherent kernel TIR: TiO2 | SiO2 200 nm (incoh) | Air, 550 nm, 60 deg, s: T -8.83e-9 -> 0, R 0.99798 -> 0.99766 (Byrnes inc_tmm, T 1.2e-19).
- Not changed: gain exit media (n = 1.5 - 0.01i, R, T = 0.0337, 0.966) and absorbing incidence media.
- incoh_absorbing (#42): absorbing incoherent layers used the pass factor of the next layer. Every other golden case is unchanged (T1).
- G8_incoh_absorbing_s: Air | Ge 12 nm (incoh) | SiO2, 550 nm, 0 rad. R 0.645883 -> 0.513132, T 0.625900 -> 0.272132 (Byrnes inc_tmm, agreement <= 3.3e-7).
- G8_incoh_absorbing_p: Air | Ge 12 nm (incoh) | SiO2, 550 nm, 0 rad. R 0.645883 -> 0.513132, T 0.625900 -> 0.272132 (Byrnes inc_tmm, agreement <= 3.3e-7).
- L_single_incoh: Air | TiO2 100 nm (coh) | Ge 12 nm (incoh) | SiO2, 550 nm, 0 rad. R 0.649486 -> 0.544965, T 0.539583 -> 0.248538 (Byrnes inc_tmm, agreement <= 3.3e-7).
- L_vectorized_incoh: the same stack at 550/600 nm and 0/30 deg. R 0.621..0.682 -> 0.525..0.589, T 0.465..0.540 -> 0.217..0.269 (Byrnes inc_tmm, agreement <= 3.3e-7).
- Opaque incoherent layers: the pass factor P is clamped at 1e-30 (Byrnes). Single and double 50 um Ge wafers are finite with T <= 1e-30 and no NaN; before: NaN for the doubly opaque stack.
- Incoherent gradient w.r.t. layer thickness: NaN -> 0 where P is clamped at 1e-30. In float32 it is also 0 for P below sqrt(finfo(float32).tiny) (~1.1e-19), where -1/P^2 would overflow; forward values are bit-identical (golden suite md5-identical). x64 is unaffected (its threshold is below the clamp).
- `compute_inc_layer_pass` with an out-of-range index now returns NaN instead of silently P = 1 (the take uses `mode="fill"` with a complex NaN). In-range values are bit-identical.
- x64_crash: crash -> works; Byrnes agreement ≤ 1.2e-12 over the x64 cross-code cases with ≤ 20 layers (6.3e-15 excluding the grazing known-bug case); 200 layers max|dR| 6.3e-7 (float32) -> 8.9e-16 (x64).
- thick_absorber_nan (FIX-04): G8_thick_absorber_s/p Air | Ge 50 um | SiO2, 550 nm, 0 rad: R, T NaN -> R 0.47643408 (f32) / 0.47643411694066007 (x64), T 2.0844273e-31 (f32) / 2.084427163550758e-31 (x64) (Byrnes tmm 0.2.0, R 0.4764341169406602, T 2.0844271635507573e-31).
- deep_stack_nan (FIX-04): G8_deep_stack (HL)^200 H quarter-wave mirror, 550 nm, 0 rad, s: float32 NaN -> R 0.9966928, T 0.0; x64 is unchanged (R 0.9966936478071983, T 8.483515119790353e-90 before and after). Byrnes tmm 0.2.0: R 0.9966936478072, T 8.483515119789563e-90.
- Layers with |Im delta| > 35 are now clamped (as Byrnes), symmetrically in sign. For such layers T is now the clamp floor, not the smaller physical value. Mid-absorber control (Ge 1.5 um, |Im delta| = 43.56, 550 nm, 0 rad): float32 T 0.0 -> 2.0844273e-31, R unchanged; x64 T 7.688494110745484e-39 -> 2.0844271635507586e-31, R changes by 1 ulp. R changes < 1e-30 in theory, at most a few ulps in float32; every finite golden case below the clamp is bit-identical.

### Documentation

- README and Sphinx docs now state only what the code does. This includes corrected units, material count, Python version and JOSS citation, plus new feature-status, units/conventions and scope pages (DOC-01).
- Added a "Known issues and affected versions" page: [Known issues](https://tmmax.readthedocs.io/en/latest/known_issues.html).
- Accuracy page (#43): measured float32 and x64 errors from 1 to 1000 layers against a float64
  oracle and Byrnes `tmm`, generated from committed JSON by `benchmarks/accuracy/report.py`;
  the D1 tolerance tiers, the known failure cases, and a precision policy (`JAX_ENABLE_X64`).
  The policy note is included in the quickstart, installation and user-guide pages.
- A weekly `accuracy` CI job re-runs the benchmark to 200 layers and fails above 3x the
  committed error. It never commits. The known-issues page links to the accuracy page.
- Example 4 is now described as a seven-layer quarter-wave mirror (R ≈ 0.95), not a 50:50 beam splitter; both notebook copies and the docs page were corrected, and a guard test pins the numbers (DOC-02).
- Documentation: `thickness_sensitivity` now documents its sampler; results unchanged (MFG-01). The docstrings state the five-step recipe, the percent maximum (not a standard deviation), the bimodal +/- pct/2 error, the `(N - 1)/N` factor from the nominal row 0, metres and radians, the return shapes, the `coherency_list` 1 = incoherent flag, and the dependence on the JAX PRNG flag `jax_threefry_partitionable` and on x32/x64; they point to MFG-02/MFG-03 for production-grade tolerancing. Example 5's p-polarisation plot is titled "p pol." (was "s pol."), and the FAQ gained "What does thickness_sensitivity compute?".
- The theory page and `make_stack` say where the picture of incoherent layers ends: a layer beyond total reflection or with strong absorption can give `R > 1`, as in Byrnes' `inc_tmm`. `docs/source/known_issues.rst`: the solver of version 1.0 in single precision on a GPU, close to 90 degrees.
- Benchmarks on a cluster node and on a Tesla T4: the new core against version 1.0 (CORE-08), very deep stacks (PERF-07) and Byrnes' `tmm`.
- The example of the solar cell uses `SiO2_Malitson1965` for the 1 mm glass plate. The film `SiO2` absorbs all light at this thickness.
- The folder `examples/` holds all 45 example notebooks, with a list in its README. The numbered examples have names that say what they show: `materials_plot_n_and_k`, `materials_add_your_own`, `antireflection_w_coating`, `quarter_wave_mirror` and `tolerance_thickness_sensitivity`. The pages `examples/example1.html` to `example6.html` of the documentation are gone.
- `database_info/README.md` lists the sources of all 71 data sets, also of the 36 newer ones from refractiveindex.info, and `materials_plot_n_and_k` draws all of them.

## [1.1.4] - 2025-10-16

The PyPI 1.1.4 package has wrong multilayer results (#44, #45); use 2.0.0 or newer.
