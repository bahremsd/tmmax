# All public names of tmmax

Made from the code by `tools/build_agent_docs.py`; do not edit. Search in this file, do not read it from top to bottom:

    grep -n "cone" api.md

`name(arguments)`: first sentence of the docstring. `...` stands for a default that is an object. `help(name)` shows units, shapes and details.
Import from the module in the heading. Not in this list means: it does not exist. Only the kernels of version 1.0 are left out (`tmmax.angle`,
`tmmax.cascaded_matmul`, `tmmax.fresnel`, `tmmax.reflect_transmit`, `tmmax.wavevector`); new code does not need them.

## tmmax.api

The public front door: `make_stack` (edge) and the pure `spectrum`, `tabulate`, `thick_substrate`.

- `make_stack(layers, thickness, *, incoherent=None, database=None, n_mat_max=None, unit_hints=True)`: Build and validate a `Stack`
- `PolPair(s, p)`: The same quantity for s and p polarization
- `solve_stack(stack, wavelengths, angles=None, *, xi=None, paired=False, polarization='s', outputs=..., chunk_size=None, interface_fn=None, interface_params=None, remat=False, n_orders=None, combine='scan')`: Shared entry of the feature packages: `(core result, nk (n_wl, N+2), xi)`
- `Spectrum(R, T, A, r=None, t=None)`: Public result of `tmmax.spectrum`: `(n_angles, n_wl)` arrays
- `spectrum(stack, wavelengths, angles=None, *, xi=None, polarization='s', chunk_size=None, interface_fn=None, interface_params=None, paired=False, combine='scan')`: Reflectance, transmittance and absorptance of a stack
- `Stack(materials, layout, thickness, incoherent=())`: A planar multilayer: incidence medium, `N` layers, exit medium
- `tabulate(stack, wavelengths)`: Evaluate every material once on `wavelengths` and return a `Stack` that only holds tables
- `thick_substrate(stack, wavelengths, angles=None, *, xi=None, polarization='s', n_orders=None, return_factors=False, chunk_size=None)`: Coated thick substrate: exactly one incoherent layer with a front and a back coating

## tmmax.stack

Layer 1: the immutable `Stack` pytree and pure helpers.

- `merge_identical(stack)`: Merge neighbouring coherent layers of the same material by adding their thicknesses
- `reverse_stack(stack)`: The same stack lit from the other side

## tmmax.incoherent

Static coherency plan of a stack: which layers form coherent groups (pure Python, no JAX).

- `coherency_structure(flags)`: Build the plan from one flag per layer (true or 1 = incoherent)
- `CoherencyStructure(groups_fwd, incoh_idx_fwd, order_fwd, groups_bwd, incoh_idx_bwd, order_bwd)`: Hashable plan

## tmmax.batch

Many stacks in one compiled call.

- `batch_stacks(stacks)`: Join stacks of different length into one batch (host side): materials are merged and short stacks are padded
- `default_in_axes(stack)`: Map over thickness `(S, N)` and, if it has two axes, layout `(S, N+2)`; share everything else
- `map_stacks(fn, stack, *args, in_axes=None, chunk_size=None, remat=False)`: `fn(stack_i, *args)` for every stack of a batch
- `pad_stack(stack, n_layers)`: Add layers of zero thickness made of the exit medium
- `random_stacks(key, *, n_stacks, n_layers, materials, thickness_range, ambient=0, substrate=-1, layers=None, allow_repeats=True, distribution='uniform')`: A batch of random coherent stacks, for data sets and global searches
- `spectrum_batch(stack, wavelengths, angles=None, *, xi=None, polarization='s', in_axes=None, chunk_size=None, remat=False)`: `spectrum` for a batch of stacks; every leaf gets a leading axis `S`
- `suggest_chunk_size(n_layers, n_angles, n_wl, *, budget_bytes=1073741824, dtype=..., grad=False)`: How many stacks fit into `budget_bytes` at once (rough)

## tmmax.validate

Edge validation of the new API: concrete values only, never called from traced code.

- `check_incidence(n0, angles=None, xi=None)`: The incidence medium must be lossless at oblique angles, and must not have gain
- `check_inputs(stack, wavelengths, angles=None, *, xi=None, polarization='s', unit_hints=True)`: Pre-flight check of the arguments of `spectrum` with concrete arrays
- `check_layer_item(item, position)`: `layers` items are names, numbers or materials
- `check_stack_args(n_media, thickness, incoherent, *, unit_hints=True)`: Shapes and values of `make_stack` arguments
- `check_stack_grid(stack, wavelengths, angles=None, *, xi=None, min_steps=4.0, warn=True)`: `tmmax.spectra.check_grid` for a `Stack`: is the grid fine enough for its coherent fringes?
- `checked(fn, *, errors=...)`: Wrap `fn(stack, wavelengths, ...)` with checks that also run under `jit` and `vmap`
- `MaterialRangeWarning`: A material table does not cover all wavelengths
- `range_messages(stack, wavelengths)`: One message for every material whose table ends inside `wavelengths` (host side)
- `suggest(name, known, n=3)`: `"Did you mean: 'TiO2'?"` or an empty string
- `unit_hint(name, values, kind)`: A friendly sentence when `values` look like nm, µm or degrees; `None` when they look fine
- `UnknownMaterialError`: A material name that no library knows

## tmmax.perf

Opt-in tools for speed: a compilation cache on disk, fewer shapes, faster compilation, many devices.

- `bucket_size(n, *, scheme='mult8')`: The next size on a short ladder: multiples of 8 up to 64, then steps of a quarter (`"mult8"`), or powers of two (`"pow2"`)
- `bucketed_spectrum(stack, wavelengths, angles=None, *, scheme='mult8', polarization='s', chunk_size=None)`: Same result as `spectrum`, but layers, wavelengths and angles are padded to sizes of `bucket_size`
- `compile_spectrum(stack, wavelengths, angles=None, *, polarization='s', compile_mode='default')`: Compile `spectrum` for these shapes now and return `f(stack, wavelengths, angles)`
- `device_mesh(n_devices=None, axis_name='d')`: All devices, or the first `n_devices`, in one row
- `enable_compilation_cache(path=None, *, min_compile_time_secs=0.0)`: Keep compiled programs on disk, so that the next Python process starts faster
- `sharded_spectrum(stack, wavelengths, angles=None, *, mesh=None, axis='wavelength', polarization='s')`: `spectrum` with the wavelengths (or `axis="angle"`) spread over several devices

## tmmax.units

Unit constants and converters.

- `C_LIGHT`
- `cm`
- `deg`
- `eV_to_m(energy_eV)`: Photon energy in eV to vacuum wavelength in metres
- `fs`
- `fs2`
- `fs3`
- `H_PLANCK`
- `HC_EV_M`
- `K_BOLTZMANN`
- `m_to_eV(wavelength_m)`: Vacuum wavelength in metres to photon energy in eV
- `m_to_wavenumber_cm1(wavelength_m)`: Vacuum wavelength in metres to wavenumber `1/lambda` in 1/cm
- `mm`
- `nm`
- `Q_ELECTRON`
- `um`
- `wavenumber_cm1_to_m(wavenumber_cm1)`: Wavenumber `1/lambda` in 1/cm to vacuum wavelength in metres

## tmmax.diagnostics

Is this result trustworthy? A second, cheap look at the same inputs as `spectrum`.

- `describe(d, *, wavelengths=None)`: What was found, in words (host side)
- `Diagnostics(ambiguous_branch, evanescent, evanescent_incidence, gain_halfspace, lossy_incidence, out_of_range, opaque_layer, max_im_phase, energy_residual, incoherent_loop_gain)`: One point of the kernel; the public `tmmax.diagnostics` adds leading axes `(n_angles, n_wl)`
- `diagnostics(stack, wavelengths, angles=None, *, xi=None, polarization='s')`: Fields with leading axes `(n_angles, n_wl)`; see `Diagnostics`
- `flagged(d)`: `(n_angles, n_wl)` bool: do not trust the result here

## tmmax.materials

Layer 1: materials as immutable pytrees, their pure `nk` rule, and host-side table checks.

- `at_composition(series, x)`: The material at composition `x`; beyond the ends the last member is used
- `at_temperature(tree, temperature_K)`: Set the temperature of every thermal material inside a material, a tuple of materials or a `Stack`
- `Cauchy(*, a, b_um2=0.0, c_um4=0.0, k_amp=0.0, k_decay_per_eV=0.0, k_edge_eV=0.0, meta=('Cauchy', '', '', '', 0.0, inf, None, False, (), ()))`: Transparent films: `n = a + b/lam^2 + c/lam^4` and an optional Urbach absorption tail
- `check_passivity(material, *, wavelengths=None, atol=1e-12)`: Problems that a passive material must not have: gain, NaN, a table that is not ascending (host side)
- `check_smooth_for_derivatives(material, wl_min_m, wl_max_m, *, order=2)`: May phase derivatives up to `order` be trusted for `material` in this wavelength range?
- `cody_lorentz(*, a_eV, e0_eV, gamma_eV, eg_eV, ep_eV, et_eV, eu_eV, eps_inf=1.0, e_max_eV=None, n_grid=1500, name='Cody-Lorentz')`: Build the model with an energy grid that is fine around the gap (host side)
- `CodyLorentz(*, eps_inf, a_eV, e0_eV, gamma_eV, eg_eV, ep_eV, et_eV, eu_eV, kk, meta=('Cody-Lorentz', '', '', '', 0.0, inf, None, False, (), ()))`: Parameters in eV; build it with `cody_lorentz`
- `composition_nk(series, x, wavelengths)`: `(n_wl, K)` index columns for compositions `x (K,)`, for graded layers
- `composition_series(members, x_values)`: Sort and check the members (host side)
- `CompositionPoint(*, members, x_members, x, meta=('alloy', '', '', '', 0.0, inf, None, False, (), ()))`: The alloy at composition `x`: the permittivity is a straight line between the two nearest members
- `CompositionSeries(members, x)`: Members at ascending compositions `x`
- `Constant(n, k=0.0, meta=('constant', '', '', '', 0.0, inf, None, False, (), ()))`: A wavelength-independent index `n + i k` (`k > 0` is loss)
- `constant(n, k=0.0, *, name='constant')`: A constant index
- `DrudeLorentz(*, eps_inf, plasma_eV=0.0, gamma_drude_eV=1.0, amp_eV2=(), e0_eV=(), gamma_eV=(), meta=('Drude-Lorentz', '', '', '', 0.0, inf, None, False, (), ()))`: Metals and transparent conductors: a Drude term plus Lorentz oscillators (energies in eV)
- `eps1_from_eps2(op, eps2, eps_ref)`: `eps1 (..., m)` from `eps2 (..., n)` on the grid
- `find_dispersion_kinks(wavelength, n, *, rel_threshold=10.0)`: Knots where the slope of `n` jumps far more than next to them: joints between two data sources
- `from_arrays(wavelength, n, k=None, *, unit, name='custom', interp='linear', extrapolation='clamp', space='wavelength', log_k=False, allow_gain=False, **meta)`: A tabulated material from host arrays
- `Gridded(wavelength, n, k, in_range)`: `n` and `k` already evaluated on a fixed wavelength grid (made by `tabulate`)
- `has_thermal_data(tree)`: Does anything in here depend on the temperature?
- `in_range(material, wavelength_m)`: `True` where the material data really covers `wavelength_m` (no clamping, no extrapolation)
- `is_material(x)`: `True` when `nk` has a rule for the type of `x`
- `kk_check(material, *, wl_min_m, wl_max_m, n_points=1500, anchor_wavelength_m=None, exclude=0.1)`: Is the index of a material consistent with its own absorption? (host side)
- `KKOperator(grid_eV, targets_eV, matrix, anchor_eV)`: `eps1(targets) = eps_ref + matrix @ eps2(grid)`
- `KKReport(wavelength_m, n_data, n_kk, max_abs_dev, excluded_fraction)`: Comparison of the stored index with the one that follows from its absorption
- `make_kk_operator(grid_eV, *, targets_eV=None, anchor_eV=None)`: Build the matrix for an ascending energy grid in eV (host side)
- `make_tabulated(wavelength_m, n, k, *, interp='pchip', space='wavelength', log_k=False, k_floor=1e-12, extrapolation='clamp', meta=('', '', '', '', 0.0, inf, None, False, (), ()))`: A table with a chosen interpolation
- `MaterialMeta(name='', source='', doi='', method='', wl_min_m=0.0, wl_max_m=inf, temperature_K=None, allow_gain=False, flags=(), provenance=())`: Static description of a material
- `Mixture(components, fractions, model='bruggeman', host=0, depolarization=0.3333333333333333)`: An effective medium
- `mixture(components, fractions, *, model='bruggeman', host=0, depolarization=0.3333333333333333)`: Mix materials (or numbers) with the given volume fractions
- `nk(material, wavelength_m)`: Complex refractive index `n + i k` at `wavelength_m` (metres), same shape as the wavelength
- `phase_fraction(temperature_K, T_c_K, width_K)`: Share of the high-temperature phase: a smooth step of the given width
- `PhaseChange(low, high, T_c_K, width_K=1.0, temperature_K=293.15, model='bruggeman')`: A material that changes from `low` to `high` around `T_c_K`; in between it is a mixture of both phases
- `porous(material, porosity, *, model='bruggeman')`: A material with a volume fraction `porosity` of empty pores
- `resolve_nk(materials, layout, wavelengths)`: Index of every medium, `(n_wl, N+2)`
- `SchottThermal(*, base, D0, D1, D2, E0, E1, lam_tk_um, T0_K=293.15, temperature_K=293.15, meta=('Schott thermal', '', '', '', 0.0, inf, None, False, (), ()))`: Change of the index of a glass by the formula of the SCHOTT data sheets (TIE-19); valid from -100 to 140 C
- `Sellmeier(*, b, c_um2, offset=0.0, meta=('Sellmeier', '', '', '', 0.0, inf, None, False, (), ()))`: Glasses and crystals: `n^2 = 1 + offset + sum b lam^2 / (lam^2 - c)`, `k = 0`
- `smooth_material(material, *, interp='cubic', space='energy', max_knots=40, wl_min_m=None, wl_max_m=None)`: A smooth copy of a dense table for phase derivatives
- `SmoothnessReport(ok, is_linear, kink_wavelength_m, max_ratio, message)`: `ok` is False when derivatives of the requested order are wrong or noisy; `message` says why
- `tabulate_materials(materials, wavelengths)`: Evaluate every material once on the grid `wavelengths (n_wl,)`
- `Tabulated(wavelength_m, n, k, interp='linear', extrapolation='clamp', meta=('', '', '', '', 0.0, inf, None, False, (), ()), n_coef=None, k_coef=None, space='wavelength', log_k=False, k_floor=1e-12)`: Measured `n` and `k` on ascending wavelengths in metres, each of shape `(M,)`
- `TaucLorentz(*, eps_inf, eg_eV, a_eV, e0_eV, c_eV, meta=('Tauc-Lorentz', '', '', '', 0.0, inf, None, False, (), ()))`: Amorphous semiconductors and many oxides; the oscillators share the gap `eg_eV`
- `temperature_series(tables, temperatures_K, *, name='temperature series')`: Join tables measured at several temperatures (host side): sorted, on the common wavelength range
- `TempSellmeier(*, S, L, temperature_K=293.15, meta=('Sellmeier(T)', '', '', '', 0.0, inf, None, False, (), ()))`: `n^2 = 1 + sum S_i(T) lam^2 / (lam^2 - L_i(T)^2)`; row `i` of `S` and `L` holds polynomial coefficients in kelvin, constant term first
- `TempSeries(*, wavelength_m, temperatures_K, n, k, temperature_K=293.15, meta=('temperature series', '', '', '', 0.0, inf, None, False, (), ()))`: Tables of one material at ascending temperatures on common wavelengths, joined by straight lines; build with `temperature_series`
- `ThermoOptic(*, base, dn_dT, dk_dT=0.0, T0_K=293.15, temperature_K=293.15, meta=('thermo-optic', '', '', '', 0.0, inf, None, False, (), ()))`: `n(T) = n(T0) + dn_dT (T - T0)`, and the same for `k`

## tmmax.materials.presets

Ready-made dispersion models with their sources (no files are read).

- `bk7_schott()`: SCHOTT N-BK7 glass, 0.3 to 2.5 µm (SCHOTT optical glass data sheet)
- `fused_silica_malitson1965()`: Fused silica at 20 C, 0.21 to 6.7 µm

## tmmax.io

Layer 2: files, caches and (for refractiveindex.info) the network.

- `as_grid(m)`: Paired points that fill a complete (angle, wavelength) rectangle, as a grid
- `builtin_names()`: Names of the packaged materials, sorted
- `DEFAULT_RII_TAG`
- `describe(material, *, database=None)`: Source, range, licence and warnings of a name or of a material object
- `export_material(material, path, *, fmt=None, wavelength_m=None, overwrite=False)`: Write a material as `csv` (the layout of the built-in tables), `npz` (with its metadata) or `yml` (refractiveindex.info page)
- `from_file(path, *, unit, columns=('wl', 'n', 'k'), delimiter=None, name=None)`: Read a text table (one header line at most) into a validated `Tabulated` material
- `list_materials(*, library='all', query=None, covers_wavelength_m=None, database=None)`: Built-in materials and those of the user's library (or of `database`), filtered
- `load_atmosphere(path, *, wavelength_unit='um')`: Read a zenith transmittance (two columns: wavelength, transmittance 0 to 1), for example an ATRAN or MODTRAN export
- `load_builtin(name, *, meta=None)`: A packaged material by name, for example `load_builtin("Si_Green2008")`
- `load_material(name, *, database=None)`: Find a material by name: built-in, then `database`, then the user folder
- `load_rii(shelf, book=None, page=None, *, tag=None, path=None, allow_network=None)`: Load a page as a material: `load_rii("main", "SiO2", "Malitson")`, a `RIIKey` or a `"ref.info-[...]"` string
- `load_spectrum(path, *, wavelength_unit='nm', irradiance_unit='W/m2/nm')`: Read a two-column text file (wavelength, spectral irradiance); header lines are skipped
- `make_measurement(wavelength, angle, y, sigma, *, quantity='T', polarization='u', layout='paired', meta=())`: Check, sort by angle and wavelength, and build a `Measurement` (host side)
- `MaterialLibrary(path, names)`: An explicit, immutable handle to a library folder
- `Measurement(wavelength, angle, y, sigma, quantity='T', polarization='u', layout='paired', meta=())`: One measured data set in SI units (metres, radians, fractions)
- `open_library(path)`: List the materials of a library folder
- `parse_horiba(text, *, delta_convention=None, sigma=None)`: A `# INCIDENCE ANGLE` entry and a `# DATA` block with columns `nm Psi Delta`
- `parse_woollam(text, *, delta_convention=None, sigma=None)`: Rows `wavelength angle psi delta [sigma_psi sigma_delta]`, with or without a leading `E`, after a unit line
- `read_csv(path, *, quantity=None, polarization=None, sigma=None, sigma_rel=None, sigma_floor=0.0, angle=None, encoding='utf-8-sig')`: Read a file with a header such as `wavelength[nm],angle[deg],T[%],sigma_T[%]`
- `read_ellipsometer(path, *, format=None, encoding='utf-8-sig', **kw)`: Read an export of WVASE or CompleteEASE (`"woollam"`) or a `.spe` file (`"horiba"`)
- `rii_catalog(*, tag='v2026-05-24', path=None, allow_network=None)`: All pages of a release
- `RIIKey(shelf, book, page, tag='v2026-05-24')`: One dataset: shelf, book (material) and page (dataset) of a database release
- `RIIOfflineError`: The page is not in the cache and the network must not be used or cannot be reached
- `save_user_material(material, name, *, overwrite=False, database=None)`: Store a tabulated material in the user folder (or in `database`) and return the `.npy` path
- `search(query, *, covers_wavelength_m=None, database=None, allow_network=None)`: `list_materials` plus the pages of refractiveindex.info
- `select(m, *, wavelength_range=None, angle=None, atol=1e-09)`: Keep a wavelength range `(low, high)` in metres and, if given, the angles close to `angle` in radians
- `suggest(name, *, n=3)`: Similar names of built-in and user materials
- `user_data_dir()`: Folder of the user's own materials: `$TMMAX_DATA_DIR` or the per-user data folder
- `write_csv(path, m, *, wavelength_unit='nm', angle_unit='deg', value_unit='1')`: Write the format of `read_csv`

## tmmax.io.stackfile

The file format `stack-v1`: a stack and a sweep in YAML or JSON.

- `dump_stack(spec, path=None, *, fmt=None)`: Text of the file; with `path` also written there
- `grids_si(spec)`: Wavelengths in metres and angles in radians
- `LayerSpec(material, thickness, incoherent=False)`: `material` is a name or `(n, k)`; `thickness` is in the length unit of the file
- `LinSpace(start, stop, num)`: `num` equal steps from `start` to `stop`, both included
- `load_stack(path)`: Read a `.json`, `.yaml` or `.yml` file
- `parse_stack(data)`: Turn the content of a file into a `StackSpec`; raises `StackFileError` with all problems
- `stack_sha256(path)`: Checksum of the file, for the record next to a result
- `StackFileError`: The file does not follow the format; the message lists every problem
- `StackSpec(incident, layers, exit, wavelength, angle=(0.0,), polarization=('s',), outputs=('R', 'T', 'A'), length_unit='nm', wavelength_unit='nm', angle_unit='deg', name='')`: Content of a stack file in its own units
- `to_make_stack_args(spec)`: Keyword arguments of `make_stack`, in metres
- `validate_stack(data)`: All problems as `"layers[1].thickness: ..."`; an empty list means that the file is fine

## tmmax.io.rii

refractiveindex.info: pages of one pinned database release, read from a local copy, the cache or the network.

- `cached_table(name)`: Write `legacy_table` once into the cache; return the file stem and the folder that `create_data` reads
- `DEFAULT_RII_TAG`
- `legacy_table(name)`: `(3, M)` float64 table `[wavelength in um, n, k]` of a `"ref.info-[...]"` name for the 1.x functions
- `parse_rii_name(name, *, tag='v2026-05-24')`: `"ref.info-[main, SiO2, Malitson]"` -> `RIIKey`; `None` for a name that is not of this kind
- `parse_rii_yaml(text, *, key, data_path='', sha256='', log_grid=2001)`: Turn the text of one page into a material
- `RIIEntry(shelf, book, page, name, data_path)`: One page of the catalogue

## tmmax.spectra

Layer 1: light sources, spectral tables and exact spectral integration.

- `am15d()`: AM1.5 direct plus circumsolar, ASTM G173-03, 900.1 W/m^2: the reference for concentrator cells
- `am15g()`: AM1.5 global on a 37 degree tilt, ASTM G173-03, 1000.4 W/m^2: the reference for flat solar cells
- `AtmosphereTable(wavelength, transmittance)`: Transmittance of the atmosphere towards the zenith
- `atmospheric_emissivity(t_zenith, cos_theta)`: `1 - t^(1/cos)` for a layered sky, `(n_angles, n_wl)`
- `box_atmosphere(wavelength, band=(8e-06, 1.3e-05), *, t_in=1.0, t_out=0.0)`: A sky that is transparent only inside `band`: a model for tests and teaching
- `check_grid(nk, thickness, wavelengths, xi=0.0, *, incoherent=(), min_steps=4.0, warn=True)`: Edge check: warn when a coherent layer has fewer than `min_steps` grid steps per fringe
- `g173_extraterrestrial()`: Extraterrestrial column of ASTM G173-03. It stops at 4000 nm (1347.9 W/m^2), so it is not ASTM E490 AM0
- `GridReport(ok, worst_layer, worst_wavelength, steps_per_fringe, messages)`: Result of `check_grid` for the worst layer
- `integrate(values, weights, *, axis=-1)`: `sum_i values_i weights_i` over the wavelength axis; a trailing channel axis of the weights is kept
- `interp_to(spectrum, wavelength)`: Irradiance on another grid, for plotting
- `make_spectral_weights(wavelengths, table, *, outside='zero', dtype=None)`: Weights `w (n_wl,)` (or `(n_wl, C)`) with `sum_i w_i f(wl_i) = int f(wl) g(wl) dwl`
- `photon_flux(spectrum, wavelength)`: Photons per area, time and wavelength interval; exactly 0 outside the table
- `photon_flux_table(spectrum)`: `(wavelength, photon flux)` on the native grid, in m^-2 s^-1 m^-1, for `make_spectral_weights`
- `planck_band_fraction(wl_min, wl_max, temperature)`: Part of `sigma T^4 / pi` that a black body emits between two wavelengths (series expansion, no grid)
- `planck_radiance_freq(omega, temperature)`: Spectral radiance in W m^-2 sr^-1 per rad/s, for `omega` in rad/s
- `planck_radiance_wl(wavelength, temperature, *, c2=None)`: Spectral radiance in W m^-2 sr^-1 per metre of wavelength
- `recommended_step(nk_fn, thickness, wavelength_range, *, xi=0.0, samples_per_fringe=6.0, min_step=1e-09, incoherent=())`: Wavelength step that resolves every coherent fringe with `samples_per_fringe` points
- `scale_spectrum(spectrum, total)`: The same shape with another total irradiance in W/m^2
- `SourceSpectrum(wavelength, irradiance)`: Spectral irradiance on strictly increasing wavelengths (not `tmmax.Spectrum`, the optical result)
- `spectral_weights(wavelengths, table, outside='zero')`: `make_spectral_weights` as a float64 NumPy array
- `SpectralGridWarning`: The wavelength grid is too coarse for the fringes of a coherent layer
- `spectrum_from_arrays(wavelength, irradiance, *, wavelength_unit='m', irradiance_unit='W/m2/m')`: Build a source from host arrays; checks that the table is finite, increasing and not negative
- `StepAdvice(step, fringe_period, limited_by_floor)`: Result of `recommended_step` (metres)
- `steps_per_fringe(nk, thickness, wavelengths, xi=0.0)`: Grid steps per interference fringe, `(n_wl - 1, N)`
- `total_irradiance(spectrum)`: Power per area in W/m^2 (trapezoid rule on the native grid)
- `transmittance_at(table, wavelength)`: Linear interpolation; the end values continue outside the table
- `uniform_grid(start, stop, step, *, dtype=None)`: `start, start + step, ...` up to and including `stop` when it is aligned; built in float64
- `weights_coverage(weights, table)`: Fraction of `int g` that the grid covers: 1.0 when the grid spans the whole table

## tmmax.fields

Layer 4: electric field, power flow and absorption inside a stack.

- `absolute_field(relative_intensity, irradiance, n0=1.0)`: `|E|` in V/m from the relative `|E|^2` and the incident irradiance in W/m^2 in a medium of index `n0`
- `absorption_coefficients(stack, wavelengths, angles=None, *, xi=None, polarization='s', paired=False, chunk_size=None)`: Five numbers per layer that describe `a(u)` exactly
- `AbsorptionCoefficients(c_forward, c_backward, c_cross, kappa2, beta2, thickness)`: `a(u) = c_forward e^(-kappa2 u) + c_backward e^(-kappa2 (d-u)) + Re(c_cross e^(i beta2 (u - d/2)))`
- `evaluate_absorption(coeffs, layer_index, z_local)`: `a` in 1/m at depths `z_local (n_z,)` measured from the top of the layers `layer_index (n_z,)`
- `field_profile(stack, wavelengths, angles=None, *, xi=None, polarization='s', points_per_layer=50, sampling='uniform', ambient=(0.0, 0.0, 0), outputs=('intensity', 'poynting_z', 'absorption'), chunk_size=None, paired=False)`: Fields and power flow at points inside every layer
- `FieldProfile(z, layer_index, intensity=None, poynting_z=None, poynting_x=None, absorption=None, E=None)`: Fields along `z`
- `high_index_peak_fraction(peaks, high)`: `max(peak in the marked layers) / max(peak in all layers)`, in `[0, 1]`
- `integrate_absorption(coeffs, layer=None, z_start=0.0, z_stop=None)`: Exact absorbed fraction of the incident power between two depths of a layer
- `integrate_absorption_weighted(coeffs, layer, weight, *, nodes=32)`: `int_0^d a(u) weight(u) du` for a smooth `weight` by Gauss-Legendre quadrature with `nodes` points
- `interface_field_intensity(stack, wavelengths, angles=None, *, xi=None, polarization='s')`: `|E|^2` just above and just below each of the `N+1` interfaces
- `InterfaceFields(z, before, after)`: `|E|^2` on both sides of every interface (they differ for p polarization)
- `layer_absorption(stack, wavelengths, angles=None, *, xi=None, polarization='s', paired=False, chunk_size=None)`: Fraction of the incident power absorbed in every layer
- `layer_peak_intensity(stack, wavelengths, angles=None, *, xi=None, polarization='s', refine_points=64, method='auto')`: Largest `|E|^2` and its depth in every layer
- `LayerAbsorption(R, T, A, power_entering)`: Power balance of a stack: `R + T + A.sum(-1) = 1` for a lossless incidence medium
- `LayerPeaks(peak, z_peak)`: Largest `|E|^2` inside every layer
- `lidt_term(stack, wavelengths, angles=None, *, polarization='s', layers=None, temperature=0.05, refine_points=32)`: Objective term `fn(thickness, data) -> scalar`: the soft maximum of the peak fields, to be minimised
- `resample_profile(stack, wavelengths, z_grid, angles=None, *, xi=None, polarization='s', outputs=('intensity', 'poynting_z', 'absorption'), chunk_size=None)`: The same fields on any depth grid `z_grid (n_z,)` in metres; `z < 0` is the incidence medium
- `smooth_max(x, *, temperature, axis=-1, where=None)`: `temperature * log(sum(exp(x / temperature)))`: between `max` and `max + temperature log n`
- `suggest_points_per_layer(thickness, n_max, wl_min, points_per_fringe=10)`: Points per layer that resolve the standing wave (host helper, returns a static tuple)
- `superstrate_absorption(stack, wavelengths, angles=None, *, xi=None, polarization='s', n_orders=None)`: `layer_absorption` for exactly one thick incoherent layer (glass), with an optional number of round trips

## tmmax.pv

Layer 4: solar cells and photodetectors.

- `active_mask(active_layers, n_layers)`: 0/1 mask of the active layers; layers are counted from 0 without the incidence medium
- `apparent_iqe(eqe_measured, R)`: `EQE / (1 - R)`
- `band_currents(x, w)`: Current density of every channel: `x (..., n_wl, K)` and `w (n_wl,)` give `(..., K)` in A/m^2
- `closure_error(losses)`: `|sum of the parts - available| / available` per angle
- `ConstantCollection(eta=1.0)`: `f = eta` everywhere
- `current_from_eqe(eqe_values, wavelength, *, spectrum=None)`: Short-circuit current in A/m^2 of an EQE spectrum `(..., n_wl)`
- `current_loss_breakdown(absorption, wavelengths, *, active_layers, spectrum=None, iqe=None)`: Split the available photocurrent
- `current_mismatch(j_subcells)`: `(max - min) / mean` over the subcells: 0 for a matched tandem
- `CurrentLosses(available, reflection, transmission, parasitic, active, uncollected)`: Current densities in A/m^2; leading axis `n_angles`
- `eqe(absorption, wavelength, *, active_layers, collection=None)`: External quantum efficiency of the active layers
- `ExcitonDiffusionCollection(length, eta=1.0, side='back', electrode='quenching')`: Excitons diffuse to a dissociating interface at the `side` of the layer; `length^2 f'' = f`
- `ExponentialCollection(length, junction_z=0.0)`: `f = exp(-|z - junction_z| / length)`: diffusion to a junction at `junction_z` in a thick layer
- `Generation(z, layer_index, rate)`: Absorbed photons per volume and time (one electron-hole pair per photon)
- `generation_rate(stack, wavelengths, angles=None, *, polarization='u', spectrum=None, layers=None, points_per_layer=50, sampling='uniform', z=None, chunk_size=64, remat=False)`: Generation rate from the exact absorption profile, summed over the spectrum
- `iqe_from_measured_eqe(eqe_measured, a_active)`: Internal quantum efficiency from a measured EQE and the calculated absorptance of the active layers
- `jsc(A, w, active)`: Pure kernel: `A (n_angles, n_wl, N)`, photon weights `(n_wl,)` and a 0/1 mask `(N,)` give `(n_angles,)` A/m^2
- `jsc_term(stack, wavelengths, *, active_layers, free_layers, spectrum=None, angle=0.0, polarization='u', iqe=None)`: Term whose `fn(params, data)` is Jsc in A/m^2 (maximise it)
- `JscData(stack, wavelengths, angle, weights, masks, free_idx, tau=0.0, polarization='u')`: Everything a photocurrent term needs besides the free thicknesses
- `lambertian_absorptance(alpha, thickness, n, *, model='yablonovitch')`: Ray-optics light-trapping limit of a slab with a perfect back mirror
- `lookup_table(stack, wavelengths, angles, *, sides=(1, -1), polarization='both')`: Tabulate R, T and layer absorption for rays from both sides
- `loss_rows(losses, layer_names, *, angle_index=0, unit='mA/cm2')`: Table for printing or plotting: `[("reflection", 3.1), ("ITO (parasitic)", 0.8), ...]`, zeros left out
- `LUT(wavelength, angle, side, pol, R, T, A)`: Probabilities to reflect, transmit and be absorbed
- `max_photocurrent(*, bandgap_ev=None, cutoff_wavelength=None, spectrum=None)`: `q int_0^wl_gap photon_flux dwl` in A/m^2: every photon above the gap gives one electron
- `photon_weights(wavelengths, spectrum=None, *, dtype=None)`: Weights `w (n_wl,)` in photons m^-2 s^-1 with `sum(w * f) = int photon_flux(wl) f(wl) dwl`
- `Q`
- `QuantumEfficiency(wavelength, eqe, iqe, a_active)`: All spectra are `(n_angles, n_wl)`
- `resolve_spectrum(spectrum=None)`: `None` means AM1.5G (ASTM G173-03)
- `responsivity(eqe, wavelength)`: `q wl EQE / (h c)` in A/W for `eqe (..., n_wl)`
- `selectivity(eqe, wavelength, *, band, reject_band)`: Mean of `eqe` in `band = (lo, hi)` divided by its mean in `reject_band` (host-built weights)
- `short_circuit_current(absorption, wavelengths, *, active_layers, spectrum=None, iqe=None)`: Jsc in A/m^2 per angle: every photon absorbed in the active layers gives `iqe` (default 1) electrons
- `smooth_min(x, tau, *, axis=-1)`: Soft minimum with width `tau` in the unit of `x`: between `min - tau log(n)` and `min`
- `spectral_peak(eqe, wavelength)`: `(peak wavelength, peak value, full width at half maximum)` of `eqe (..., n_wl)`
- `StepCollection(z1, z2)`: `f = 1` between two depths and 0 elsewhere (dead layers)
- `subcell_currents(absorption, wavelengths, *, subcells, spectrum=None, iqe=None, include_exit=False)`: Current density of every subcell, `(n_angles, n_sub)` in A/m^2. `iqe`: scalar, `(n_wl,)` or `(n_sub, n_wl)`
- `subcell_currents_from_weights(A, w, masks)`: Pure kernel: `A (n_angles, n_wl, N)`, `w (n_wl,)` or `(n_sub, n_wl)` give `(n_angles, n_sub)` in A/m^2
- `subcell_masks(subcells, n_layers, *, include_exit=False)`: 0/1 masks `(n_sub, N)` from inner-layer indices per subcell, top subcell first
- `TabulatedCollection(z_grid, values)`: `f` linear between the points `(z_grid, values)` and constant outside them
- `tandem_term(stack, wavelengths, *, subcells, free_layers, spectrum=None, angle=0.0, polarization='u', tau=1.0, iqe=None)`: Term whose `fn(params, data)` is the soft minimum of the subcell currents in A/m^2 (maximise it)
- `to_mA_per_cm2(j)`: A/m^2 to mA/cm^2
- `two_terminal_current(j_subcells, *, smoothness=0.0)`: Current of a series-connected stack: the smallest subcell current

## tmmax.measurement

Layer 4: what an instrument does to an ideal spectrum.

- `angle_average(tree, weights, *, axis=0)`: `sum_k w_k x_k` over `axis` of every leaf
- `AngleQuadrature(xi, w_s, w_p)`: Rays of a beam
- `bandwidth_average(spectrum_fn, wavelengths, quad)`: Average `spectrum_fn(wavelengths) -> (..., n_wl)` over the slit with one call on the expanded grid
- `biconical(layers, thickness, wavelengths, quad, *, quantity='T', incoherent=None)`: `cone_average` from layer names (edge function)
- `camera_cone(chief_ray, f_number, *, convention='paraxial')`: Cone of a lens of the given f-number whose chief ray hits the filter at `chief_ray` radians
- `check_measurement(measurement)`: Edge check: consistent parts, weights that add up
- `collimated(angle=0.0, *, n0=1.0, polarization=None)`: A parallel beam at one angle
- `cone_average(stack, wavelengths, quad, *, quantity='T', chunk_size=None)`: `R`, `T` or `A` of a stack in a cone, `(n_wl,)`
- `cone_quadrature(half_angle, *, tilt=0.0, n_theta=16, n_phi=16, weighting='projected', polarization='unpolarized', pol_azimuth=0.0, collection_half_angle=None, medium_index=1.0, cone_in='medium')`: A uniformly filled cone
- `degree_from_ratio(i_s, i_p)`: Degree of polarization (azimuth 0) from the powers behind an analyser along s and p
- `diffuse_quadrature(n=16, *, medium_index=1.0)`: Lambertian light from the whole hemisphere: `int_0^1 X(mu) 2 mu dmu` with `mu = cos(angle)`
- `expand_wavelengths(wavelengths, quad)`: All sampled wavelengths `(n_wl * n_k,)`, the nominal wavelength being the slow axis
- `gaussian_beam_quadrature(waist, wavelength, *, tilt=0.0, n_theta=16, n_phi=16, medium_index=1.0)`: Angular spectrum `exp(-2 theta^2 / theta_d^2)` of a Gaussian beam with `theta_d = wavelength / (pi waist n)`
- `half_angle_from_fnumber(N, *, convention='paraxial')`: Half-angle in radians of an f/N cone: `"paraxial"` = arctan(1/2N), `"na"` = arcsin(1/2N)
- `hemispherical(*, medium_index=1.0, n=16)`: Lambertian illumination
- `measure(forward, params, wavelengths, measurement, *, quantity='T')`: Measured `R`, `T` or `A` at the nominal wavelengths, `(n_wl,)`
- `Measurement(cone=None, bandwidth=None, polarization=None, xi=0.0, scale=1.0, substrate_orders=None)`: What the instrument does to the ideal spectrum
- `measurement_cost(measurement, n_wl)`: Number of solver points `(angles x wavelengths x polarizations)`, to choose a `chunk_size`
- `microscope(na, *, medium_index=1.0, n_theta=16)`: Objective with numerical aperture `na` in a medium of index `medium_index`
- `mix_polpair(pair, weights, *, sensitivity=None)`: Mix `R`, `T` and `A` of a `PolPair[Spectrum]`; amplitudes cannot be mixed and become `None`
- `partially_polarized(Xs, Xp, *, degree, azimuth, sensitivity=None)`: Power for a partially polarized beam
- `PartialSpec(layer, n_nodes=16, kind='uniform')`: One partially coherent layer (static)
- `phase_averaged_spectrum(stack, wavelengths, angles=None, *, xi=None, polarization='s', partial, spread, chunk_size=None)`: `R, T, A` averaged over the round-trip phase `2 k0 Re(q) d` of the marked layers
- `polarization_weights(*, degree=0.0, azimuth=0.0, stokes=None)`: `(w_s, w_p)`, adding up to 1
- `PolarizationState(degree=0.0, azimuth=0.0, sensitivity=None)`: Linear polarization of a collimated beam (`tmmax.measurement.polarization`)
- `quad_angles(quad, n0=1.0)`: Angles of incidence in radians in a medium of index `n0` (for display or the legacy `tmm()`)
- `reduce_bandwidth(expanded, quad, n_wl)`: Contract `(..., n_wl * n_k)` to `(..., n_wl)` for every leaf
- `slit_quadrature(fwhm, *, shape='triangle', n=9, space='wavelength')`: Nodes of a slit function with full width at half maximum `fwhm` (metres, or 1/m in wavenumber space)
- `SpectralQuadrature(offsets, weights, space='wavelength')`: Offsets around every nominal wavelength: metres for `"wavelength"`, 1/m for `"wavenumber"`
- `spectrophotometer(*, sbw, half_angle=0.0, polarization=None, n_theta=6, n_slit=9)`: Normal-incidence instrument with a triangular slit of spectral bandwidth `sbw` (metres)
- `sphere_d8(*, specular='included', aperture=0.0, sbw=0.0)`: Integrating sphere d/8 deg
- `spread_from_bandwidth(wavelength, fwhm, n_group, thickness, cos_theta=1.0)`: Standard deviation of the round-trip phase for a Gaussian line of width `fwhm` (metres): use `kind="gaussian"`
- `spread_from_roughness(wavelength, n, sigma_d, cos_theta=1.0)`: Standard deviation of the round-trip phase for a thickness spread `sigma_d`
- `stack_forward(stack, xi, wavelengths, *, orders=None)`: `PolPair` of `Spectrum` for a `Stack`: the default `forward` of `measure`
- `suggest_n_nodes(rho, tol=1e-06)`: Nodes needed when the round-trip amplitude of the layer is `rho = |r1 r2| P` (host side)
- `unpolarized(Xs, Xp)`: Mean of the powers of s and p
- `weighted_average(tree, weights, *, axis=0)`: `sum_k w_k x_k` over `axis` of every leaf

## tmmax.ellipsometry

Layer 4: ellipsometry.

- `chi2_psi_delta(model, data, sigma_psi, sigma_delta)`: Chi-square on Psi and Delta with the Delta difference taken on the circle
- `circular_diff(a, b)`: `a - b` on the circle, in `[-pi, pi)`
- `degree_of_polarization(x)`: `sqrt(N^2 + C^2 + S^2)`: 1 for a coherent stack
- `delta_from_byrnes(delta_b)`: `Delta` of Byrnes' `tmm.ellips` (`angle(-r_p/r_s)`) to the tmmax convention: `pi - Delta_B`
- `delta_to_byrnes(delta)`: tmmax `Delta` to Byrnes' range `(-pi, pi]`
- `depolarization_index(M)`: Gil and Bernabeu index: 1 for a non-depolarizing sample, 0 for an ideal depolarizer
- `EllipsometryResult(psi, delta, N, C, S, rho)`: `(n_angles, n_wl)` arrays; angles in radians
- `evaluate(stack, wavelengths, angles=None, *, xi=None, mode='reflection', delta_range='0_2pi', paired=False)`: Psi, Delta, N, C, S and rho in reflection or transmission
- `evaluate_incoherent(stack, wavelengths, angles=None, *, xi=None, backside_fraction=1.0, mode='reflection')`: N, C, S and the degree of polarization `P` of a stack with thick layers
- `fold_delta_0_pi(delta)`: `|Delta|` on the circle: an instrument that only sees `cos(Delta)` cannot tell the sign
- `from_names(layers, thickness, wavelengths, angles, *, database=None, mode='reflection', delta_range='0_2pi')`: `evaluate` from layer names (edge function)
- `incoherent_intensities(stack, wavelengths, angles=None, *, xi=None, backside_fraction=1.0, mode='reflection')`: Averaged `R_pp`, `R_ss` and `X_ps` of a stack, with any pattern of thick layers
- `IncoherentResult(intensities, ncs, P)`: Intensities, N, C, S and the degree of polarization, each `(n_angles, n_wl)`
- `intensities(pair, *, mode='reflection')`: `|r_p|^2`, `|r_s|^2` and `r_p conj(r_s)` of a coherent `PolPair`
- `jones_to_mueller(J, *, s34_sign=-1)`: Mueller matrix `(..., 4, 4)` of a Jones matrix `(..., 2, 2)` in the basis (p, s); no depolarization
- `measured_ncs(x)`: `((N, C, S), P)` of averaged intensities
- `mueller(pair, *, mode='reflection', normalized=True, s34_sign=-1)`: Mueller matrix of a coherent isotropic stack from its `PolPair`
- `mueller_from_intensities(x, *, s34_sign=-1)`: Mueller matrix of averaged intensities (partly depolarized light), `M[0,0] = (R_pp + R_ss) / 2`
- `mueller_from_ncs(x, *, s34_sign=-1, intensity=None)`: Mueller matrix of an isotropic sample, normalised to `M[0,0] = 1` or scaled by `intensity`
- `NCS(N, C, S)`: `N = cos 2Psi`, `C = sin 2Psi cos Delta`, `S = sin 2Psi sin Delta`
- `ncs(pair, *, mode='reflection')`: N, C, S of a coherent stack, without a division by `r_s`
- `ncs_from_intensities(x)`: N, C, S of (averaged) intensities; `N^2 + C^2 + S^2` is below 1 when the light is depolarized
- `ncs_from_rae(alpha, beta, polarizer_angle)`: `(N, C)` from rotating-analyser coefficients
- `ncs_sigma(psi, delta, sigma_psi, sigma_delta)`: Standard deviations of N, C, S from those of Psi and Delta (first order, independent errors)
- `normalize_mueller(M)`: Divide by `M[0, 0]`
- `PolarizedIntensities(R_pp, R_ss, X_ps)`: Powers of p and s and their correlation
- `pseudo_dielectric(ratio, theta, *, n_ambient=1.0)`: Apparent `eps1 + i eps2` from `rho = r_p / r_s` at the angle `theta` (radians, broadcast against `ratio`)
- `pseudo_nk(ratio, theta, *, n_ambient=1.0)`: Apparent index `n + i k` with `k >= 0`
- `psi_delta(pair, *, mode='reflection', delta_range='0_2pi')`: Psi and Delta in radians
- `psi_delta_from_ncs(x, *, delta_range='0_2pi')`: Psi and Delta of N, C, S (also for partly depolarized light, where Psi uses the polarized part)
- `psi_delta_from_rho(ratio, *, delta_range='-pi_pi')`: Inverse of `rho_from_psi_delta`
- `PsiDelta(psi, delta)`: Ellipsometric angles in radians
- `rae_fourier(x, polarizer_angle)`: Fourier coefficients `(alpha, beta)` of a rotating analyser: signal `1 + alpha cos 2A + beta sin 2A`
- `reported_psi_delta(x, *, instrument='ideal')`: Psi and Delta as reported
- `rho(pair, *, mode='reflection')`: `r_p / r_s` (or `t_p / t_s`) of a `PolPair`
- `rho_from_psi_delta(psi, delta)`: `tan(Psi) exp(-i Delta)`
- `stack_intensities(stack, wl, angles, *, xi=None, backside_fraction=1.0)`: The ideal forward model, for coherent stacks and for stacks with thick layers
- `substrate_rho(eps, theta, *, n_ambient=1.0)`: `rho` of a bare substrate with dielectric function `eps`
- `to_degrees(x)`: Every array of a tuple, or one array, in degrees
- `with_angle_spread(forward, *, n_nodes=7, shape='uniform')`: Average over an in-plane angular spread `aoi_spread`: the full width in radians (FWHM for `"gaussian"`)
- `with_bandwidth(forward, *, n_nodes=7, shape='gaussian')`: Average over the bandwidth `bandwidth_fwhm` in metres; the materials are evaluated at every shifted wavelength
- `with_thickness_nonuniformity(forward, *, n_nodes=9, distribution='gaussian', layers=None)`: Average over a relative thickness spread `thickness_sigma` (standard deviation, scalar or `(N,)`)
- `woollam_mse(model, data, n_params)`: `1000 sqrt(sum of squared N, C, S differences / (3 n - m))` for `n` points and `m` parameters
- `wrap_delta(delta, delta_range='0_2pi')`: Wrap an angle to `[0, 2 pi)` or, with `"-pi_pi"`, to `(-pi, pi]`

## tmmax.ultrafast

Layer 4: phase, group delay and dispersion of coatings.

- `angle_average(d, *, weights=None)`: Weighted mean over the angle axis, for a slightly convergent beam
- `angular_phase(stack, wavelengths, angles=None, *, xi=None, polarization='s', side='front', quantity='r', min_power=1e-06, crit_margin=0.001)`: Phase derivative with respect to the in-plane wavevector, and the beam shift `-(1/k0) d phase / d xi`
- `AngularPhase(xi, phase, dphi_dxi, shift, power, valid)`: Arrays `(n_angles, n_wl)`
- `band_variance(obs, thickness, covariance, *, weights=None, tolerance=1.0)`: Weighted mean of the variance in units of `tolerance^2`
- `band_weights(wavelength, lo_m, hi_m, *, power=None, min_power=0.0)`: 1 inside the band and 0 outside; with `power` also 0 where the light is too weak to have a phase
- `bounces(d, n)`: `n` equal passes or reflections
- `BulkDispersion(n, n_group, gvd_fs2_per_mm, tod_fs3_per_mm)`: Dispersion of a material, `(n_wl,)` arrays
- `C_M_PER_FS`
- `check_dispersion(stack, wavelengths, *, orders=(1, 2, 3))`: Messages about materials whose tables cannot give the requested derivatives, and about float32 (host side)
- `check_same_grid(*parts, rtol=1e-09)`: Raise if two elements were calculated on different frequencies (host side)
- `coated_plate_transmission(front, plate, back)`: The directly transmitted pulse of a thick plate with two coatings
- `combine(*parts)`: One pass through all elements
- `derivative_tower(fn, x, order)`: `(f, f', ..., f^(order))` of a function of one real number, by nested forward mode
- `Dispersion(omega, wavelength, phase, gd, gdd, tod, fod, power)`: Arrays `(n_angles, n_omega)`; `omega` and `wavelength` are `(n_omega,)`
- `dispersion(stack, wavelengths=None, *, omegas=None, angles=None, xi=None, polarization='s', side='front', quantity='r', orders=(1, 2, 3), smoothness='warn', method='nested')`: `dispersion_at` for wavelengths in metres, with checks (host side)
- `dispersion_at(stack, omega, *, angles=None, xi=None, polarization='s', side='front', quantity='r', orders=(1, 2, 3), method='nested')`: Phase derivatives of `r` or `t` at the frequencies `omega (n_omega,)` in rad/fs
- `dispersion_observable(stack, wavelengths=None, *, omegas=None, angles=None, field='gdd', polarization='s', side='front', quantity='r')`: Build the observable (host side)
- `DispersionObservable(stack, omega, angles=None, polarization='s', side='front', quantity='r', field='gdd')`: `thickness (N,) -> GD, GDD or TOD (n_angles, n_omega)`; usable with every function of `tmmax.manufacturing`
- `DispersionTolerance(omega, nominal, std_linear, jacobian, mc)`: Arrays `(n_angles, n_omega)`; the Jacobian has a last axis `N` and is per metre
- `dispersive_mirror_merit(disp, *, r_min, r_tol, gdd_target, gdd_tol, weights=None)`: Reflectance floor plus GDD error of a `Dispersion` or a `PolPair` of them
- `dispersive_mirror_term(*, r_min, r_tol, gdd_target, gdd_tol, weights=None, weight=1.0)`: `dispersive_mirror_merit` as a term
- `gd_error(gd, gd_target, *, weights=None, tolerance=1.0, free_offset=True, offset_axis=-1)`: Mean squared group-delay error
- `gd_term(gd_target, *, weights=None, tolerance=1.0, weight=1.0, free_offset=True)`: `gd_error` as a term for `tmmax.optim.objective(terms, dispersion_at(...))`
- `gdd_error(gdd, gdd_target, *, tolerance, weights=None)`: Mean squared GDD error
- `gdd_ripple(gdd, *, tolerance, weights=None, beta=None)`: Squared peak-to-peak GDD in units of the tolerance (smooth maximum minus smooth minimum)
- `gdd_sigma_penalty(thickness, data)`: `band_variance` as `fn(params, data)` with `data = (observable, covariance, weights, tolerance)`
- `gdd_term(gdd_target, *, tolerance, weights=None, weight=1.0)`: `gdd_error` as a term
- `gdd_tolerance(obs, error_model, key=None, *, n_samples=0, batch_size=256, deposition_order='from_exit')`: Nominal curve and its standard deviation by linear propagation; with `key` and `n_samples` also by Monte Carlo
- `gti_gdd(omega, *, R, t0_fs, phase_offset=0.0)`: GDD in fs^2 of the same interferometer
- `gti_group_delay(omega, *, R, t0_fs, phase_offset=0.0)`: Group delay in fs of a Gires-Tournois interferometer: front reflectance `R`, round trip `t0_fs`, perfect back mirror
- `lateral_shift(stack, wavelengths, angles=None, **kw)`: Beam shift along the surface in metres, NaN where `AngularPhase` says it is not valid
- `material_dispersion(material, wavelength_m)`: Index, group index, GVD and third-order dispersion
- `omega_to_wavelength(omega)`: Angular frequency in rad/fs to vacuum wavelength in metres
- `phase_derivatives(amplitude_fn, omega, *args, order=2, min_power=0.0)`: GD, GDD, TOD and FOD of `amplitude_fn(omega, *args)` at every `omega`
- `phase_error(phase, phase_target, omega, *, weights=None, tolerance=1.0, free_constant=True, free_linear=True)`: Mean squared phase error of unwrapped or wrapped phases, without the parts that only shift a pulse or its carrier
- `phase_slope(fn, x, *args)`: `(d phase / d x, |a|^2)` of `a = fn(x, *args)` for one real number `x`
- `PhaseDerivatives(phase, gd, gdd, tod, fod, power)`: Phase in rad (wrapped), its derivatives in fs, fs^2, fs^3, fs^4, and `|a|^2`
- `plate_phase(material, length_m, omega, *, angle_of_incidence=0.0, n_incidence=1.0, order=3)`: Phase derivatives of one pass through a plate, without its surfaces
- `precision_advice(optical_thickness_m, *, order=2, max_gdd_fs2=0.0, dtype=None)`: Reasons to switch to float64 for a phase calculation (host side); an empty tuple means float32 is fine
- `qw_center_delay(n0, n_high, n_low, center_wavelength_m, *, first='H')`: Group delay in fs at the centre of a thick quarter-wave mirror whose first layer is `"H"` or `"L"`
- `reflectance_error(power, r_target, *, tolerance, weights=None)`: Mean squared error of R (or T) on both sides of the target
- `reflectance_floor(power, r_min, *, tolerance, weights=None, beta=None)`: Penalty only where the power is below `r_min`; smooth, with sharpness `beta` (default `5 / tolerance`)
- `sellmeier_gvd(wavelength_m, b, c_um2)`: Group velocity dispersion in fs^2/mm of `n^2 = 1 + sum b lam^2 / (lam^2 - c)`
- `systematic_shift(obs, relative_error, *, material_mask)`: First-order change when all layers in `material_mask (N,)` are too thick by `relative_error`
- `unwrap_phase(phase, axis=-1)`: Continuous phase for plots
- `wavelength_to_omega(wavelength_m)`: Vacuum wavelength in metres to angular frequency in rad/fs

## tmmax.color

Layer 4: colour of coatings.

- `adaptation_matrix(src_white, dst_white, *, method='bradford')`: Matrix `M` with `XYZ_new = M @ XYZ`: `"bradford"`, `"cat02"`, `"von_kries"` or `"xyz_scaling"`
- `angle_color_stability(stack, weights, angles, *, metric='dE2000', polarization='u', side='front', mode='R', reference_index=0, chroma_floor=1.0, smooth_max_beta=None)`: Colour differences against `angles[reference_index]`
- `AngleColorReport(angles, Lab, dE_vs_reference, max_dE, dab, hue_shift, chroma, travel)`: Colour along the angles, compared with the reference angle
- `chart_trajectory(chart, kind='ab')`: Points for a plot: `"ab"` gives `(a*, b*)`, `"xy"` the chromaticity
- `check_color_range(stack, weights)`: Messages about materials whose table does not cover the grid of `weights` (host side)
- `chromatic_adaptation(XYZ, src_white, dst_white, *, method='bradford')`: XYZ under `src_white` to the matching colour under `dst_white`
- `cie_damage_factor(values, weights)`: `sum(values * weights)` over the wavelength axis
- `color_ellipsoid(cov_Lab, *, confidence=0.95, plane='ab')`: Confidence ellipse in the a*, b* plane, or ellipsoid in Lab with `plane="Lab"` (host side, for plots)
- `color_jacobian(obs, thickness=None, *, mode='fwd')`: `d Lab / d thickness (..., 3, N)` per metre
- `color_map_from_thickness_field(stack, weights, field, *, angle=0.0, chunk_size=None, **color_kw)`: The picture of a part with the measured or simulated thicknesses `field (H, W, N)`, for example an oil film or a lens edge
- `color_map_two_layers(stack, weights, layers, grid_a, grid_b, *, angle=0.0, chunk_size=None, **color_kw)`: Colour over the thicknesses of two layers, fields `(n_a, n_b, 3)`
- `color_monte_carlo(obs, error_model, key, *, n_samples=1000, metric='dE2000', tolerance=None, batch_size=1024, **kw)`: Colour spread for an error model of `tmmax.manufacturing`
- `color_of(stack, weights, *, side='front', mode='R', angle=0.0, polarization='u', rgb_space=None, gamut='desaturate', adaptation='bradford')`: Colour of a stack in reflection (`mode="R"`) or transmission (`"T"`)
- `color_report(stack, *, illuminant='D65', observer='CIE1931_2', wavelengths=None, **color_kw)`: `color_of` in one call, with a range check (host side)
- `color_sensitivity_linear(obs, *, sigma=None, covariance=None)`: Spread of the colour for independent errors `sigma (N,)` in metres, or for a thickness `covariance (N, N)`
- `color_setup(wavelengths=None, *, illuminant='D65', observer='CIE1931_2', extrapolation='hold', wavelength_range=(3.8e-07, 7.8e-07), step=5e-09, dtype=None)`: Weights on a uniform grid (host side)
- `color_target_loss(Lab, target_Lab, *, metric='dE2000_squared', tolerance=0.0, beta=50.0)`: Squared colour difference; differences below `tolerance` cost almost nothing
- `color_target_term(weights, target_Lab, *, mode='R', metric='dE2000_squared', tolerance=0.0, angle_weights=None, weight=1.0, index=None, name='color_target')`: `color_target_loss` as a term for `tmmax.optim.objective(terms, spectrum(...))`
- `color_vs_thickness(stack, weights, layer, thicknesses, *, angle=0.0, chunk_size=None, **color_kw)`: Colour while one layer grows
- `color_vs_thickness_and_angle(stack, weights, layer, thicknesses, angles, *, chunk_size=None, **color_kw)`: Colour over thickness and angle, fields `(n_d, n_angles, 3)`
- `color_worst_case(obs, bounds, *, method='linear_vertices', metric='dE2000', n_starts=8, steps=100, key=None)`: Search the worst thickness errors within `bounds (N,)` metres, for one angle
- `ColorChart(axes, color)`: `axes` of the chart and a `ColorResult` whose fields lead with those axes
- `ColorimetricWeights(wavelengths, W, white_XYZ, observer, illuminant, extrapolation)`: `XYZ = spectrum @ W` for spectra on `wavelengths`; `white_XYZ` is the perfect white with `Y = 100`
- `ColorMonteCarlo(Lab, dE, mean, std, p50, p95, p99, lab_shift, yield_, yield_se)`: Statistics over simulated parts
- `ColorObservable(stack, weights, angle=0.0, side='front', mode='R', polarization='u')`: `thickness (N,) -> Lab (..., 3)`; usable with every function of `tmmax.manufacturing`
- `ColorRangeWarning`: A material table does not cover the visible range
- `ColorResult(XYZ, xyY, Lab, LCh, luminous, rgb=None, in_gamut=None)`: Colour coordinates on a last axis of length 3. `luminous` is `Y / 100`
- `ColorSensitivity(Lab, jacobian, cov_Lab, rms_dE76, layer_contribution, rms_dE2000)`: First-order effect of thickness errors
- `damage_weights(wavelengths, *, solar=None, band=(3e-07, 7e-07), dtype=None)`: Weights for the fading of materials, `solar * exp(3.6 - 12 wavelength_um)` (CIE 89/3 relative damage function)
- `daylight_chromaticity(cct)`: `(x, y)` of CIE daylight between 4000 K and 25000 K
- `daylight_illuminant(cct, wavelengths=None)`: CIE daylight of a colour temperature as a table (host side)
- `daylight_spd(cct, wavelengths, basis)`: CIE daylight spectrum, 100 at 560 nm
- `delta_E2000(Lab1, Lab2, *, kL=1.0, kC=1.0, kH=1.0)`: CIEDE2000. The formula has small jumps where two hues are 180 degrees apart; that is part of its definition
- `delta_E2000_squared(Lab1, Lab2, *, kL=1.0, kC=1.0, kH=1.0)`: Square of CIEDE2000: smooth at zero, so prefer it as a loss
- `delta_E76(Lab1, Lab2)`: Distance in Lab
- `delta_E94(Lab1, Lab2, *, application='graphic_arts')`: CIE 1994; `Lab1` is the reference
- `delta_E_CMC(Lab1, Lab2, *, l=2.0, c=1.0)`: CMC(l:c); `Lab1` is the reference
- `display_error(XYZ, rgb_result, *, space='sRGB', source_white_XYZ=None)`: CIEDE2000 between the true colour and the colour on the screen
- `Ellipsoid(semi_axes, axes, angle_deg)`: Region that holds a share `confidence` of the colours
- `emission_to_XYZ(spd, wavelengths, *, extrapolation='zero', observer='CIE1931_2', absolute=False)`: XYZ of a light source `spd (..., n_wl)` (host side)
- `hue_chroma_loss(Lab, *, hue_deg=None, hue_halfwidth=10.0, min_chroma=None, max_chroma=None, chroma_floor=1.0, beta=1.0)`: Ask for a hue window and a chroma range in Lab units, with any lightness
- `hue_chroma_term(weights, *, hue_deg=None, hue_halfwidth=10.0, min_chroma=None, max_chroma=None, mode='R', angle_weights=None, weight=1.0, index=None, name='hue')`: `hue_chroma_loss` as a term
- `illuminant_from_arrays(wavelength, spd, *, wavelength_unit='nm', name='user')`: Your own light source, for example an LED (host side)
- `lab_angle_derivative(stack, weights, angles, **color_kw)`: `d Lab / d angle` per radian, `(n_angles, 3)`
- `Lab_to_LCh(Lab)`: Lightness, chroma and hue angle in `[0, 360)` degrees; a neutral colour has hue 0
- `Lab_to_XYZ(Lab, white_XYZ)`: Inverse of `XYZ_to_Lab`
- `LCh_to_Lab(LCh)`: Inverse of `Lab_to_LCh`
- `luminous_reflectance(values, weights)`: `sum(values * weights)` over the wavelength axis
- `luminous_target_loss(Y, *, target, mode='equal', beta=100.0)`: Squared error of the luminous reflectance (0 to 1): `mode` is `"equal"`, `"min"` or `"max"`
- `luminous_term(weights, *, target, kind='equal', mode='R', angle_weights=None, weight=1.0, index=None, name='luminous')`: `luminous_target_loss` as a term
- `luminous_transmittance(values, weights)`: `sum(values * weights)` over the wavelength axis
- `make_colorimetric_weights(wavelengths, *, extrapolation, observer='CIE1931_2', illuminant='D65', dtype=None)`: Build the weights for a wavelength grid in metres (host side, once per grid)
- `normalise_brightness(XYZ, mode, *, y_ref=100.0)`: Scale XYZ to 0 to 1: `"absolute"` divides by `y_ref`, `"max"` by the largest Y of all colours, `"Y"` gives every colour `Y = 0.5`
- `pattern_invisibility_loss(Lab_a, Lab_b, *, metric='dE2000_squared')`: Squared difference between the coated and the etched area of a pattern (touch panels)
- `photometric_weights(wavelengths, *, illuminant='D65', efficiency='photopic', band=(3.8e-07, 7.8e-07), dtype=None)`: Weights `(n_wl,)` with sum 1 for the visible transmittance: light source times eye sensitivity
- `planck_illuminant(wavelengths, temperature, *, c2=None)`: Black-body spectrum, 100 at 560 nm
- `rgb_to_hex(rgb)`: `"#rrggbb"` strings for a list of encoded colours `(n, 3)` (host side)
- `RGB_to_XYZ(rgb, *, space='sRGB')`: Encoded RGB to XYZ (0 to 100) relative to D65. Pure
- `RGBResult(rgb, rgb_linear, in_gamut)`: `rgb` is encoded for the screen; `rgb_linear` is the light before the gamut was handled
- `solar_direct_absorptance(T, R, weights)`: `1 - transmittance - reflectance` of the solar average
- `solar_direct_reflectance(values, weights)`: `sum(values * weights)` over the wavelength axis
- `solar_direct_transmittance(values, weights)`: `sum(values * weights)` over the wavelength axis
- `solar_weights(wavelengths, *, solar=None, band=(3e-07, 2.5e-06), dtype=None)`: Weights for solar averages
- `spectrum_to_color(R, weights, *, rgb_space=None, gamut='desaturate', adaptation='bradford')`: Colour of a reflectance or transmittance `(..., n_wl)`
- `spectrum_to_XYZ(spectrum, weights)`: Reflectance or transmittance `(..., n_wl)` to XYZ `(..., 3)`
- `uv_transmittance(values, weights)`: `sum(values * weights)` over the wavelength axis
- `uv_weights(wavelengths, *, solar=None, band=(3e-07, 3.8e-07), dtype=None)`: Weights for the ultraviolet part of the sun
- `weighted_average(values, weights)`: `sum(values * weights)` over the wavelength axis
- `WorstCase(dE_max, delta_d, Lab_worst, bound)`: Largest colour error inside the box `|delta_d| <= bounds`
- `xyY_to_XYZ(xyY)`: Inverse of `XYZ_to_xyY`
- `XYZ_to_Lab(XYZ, white_XYZ)`: CIELAB for the given white
- `XYZ_to_Luv(XYZ, white_XYZ)`: CIELUV for the given white
- `XYZ_to_RGB(XYZ, *, space='sRGB', gamut='desaturate', adaptation='bradford', source_white_XYZ=None, normalization='absolute', y_ref=100.0)`: Encoded RGB of XYZ colours (0 to 100)
- `XYZ_to_uv_prime(XYZ)`: CIE 1976 `u', v'`, `(..., 2)`
- `XYZ_to_xyY(XYZ, *, fallback_xy=(0.3333333333333333, 0.3333333333333333))`: Chromaticity `x, y` and `Y`

## tmmax.thermal

Layer 4: thermal emission and radiative cooling.

- `band_emissivity(eps, wavelengths, temperature, *, band=None)`: Mean of `eps (..., n_wl)` weighted with the black-body spectrum, over the grid or a `band` in metres
- `check_planck_coverage(wavelengths, temperature, *, min_fraction=0.99)`: Raise if the grid misses more than `1 - min_fraction` of the thermal radiation (host side)
- `cooling_power(eps_dir, eps_sun, setup, T, T_amb, *, h_c=0.0)`: Heat balance from emissivities `eps_dir (n_quad, n_wl)` and `eps_sun (n_wl,)` (towards the sun)
- `cooling_power_of_stack(stack, setup, T, T_amb, *, theta_sun=0.0, h_c=0.0)`: `cooling_power` with the emissivity calculated from a stack
- `cooling_setup(wavelengths, *, t_atm, solar='am15g', solar_cos=1.0, n_quad=16)`: Prepare a calculation (host side)
- `CoolingPower(P_rad, P_atm, P_sun, P_nonrad, P_net)`: Terms of the balance in W/m^2
- `CoolingSetup(wavelengths, xi, w_theta, eps_atm, solar)`: Grid, directions, sky and sun
- `directional_emissivity(stack, wavelengths, angles=None, *, xi=None, polarization='u')`: `(n_angles, n_wl)` emissivity towards the front: `1 - R - T`
- `emitted_power(eps_h, wavelengths, temperature)`: Power in W/m^2 that a surface with hemispherical emissivity `eps_h (..., n_wl)` radiates on this grid
- `equilibrium_temperature(eps_dir, eps_sun, setup, T_amb, *, h_c=0.0, bracket=(100.0, 500.0), n_iter=60)`: Temperature in kelvin where `P_net = 0`, by bisection; differentiable through the implicit function theorem
- `hemispherical_emissivity(stack, wavelengths, *, n_quad=24, polarization='u', medium_index=1.0)`: `(n_wl,)` emissivity averaged over the hemisphere with the cosine law
- `lowe_normal_emissivity(R_normal, wavelengths, *, T_normal=None, temperature=283.0, band=(5e-06, 5e-05))`: Normal emissivity of coated glass, `1 - R` averaged over the black body at `temperature`
- `photothermal_efficiency(alpha_s, eps_th, T, *, concentration=1.0, irradiance=1000.0)`: Useful heat over incident sunlight: `alpha_s - eps_th sigma T^4 / (C I)`
- `solar_absorptance(A, weights)`: Absorbed fraction of the sunlight; `weights = tmmax.spectra.make_spectral_weights(wavelengths, tmmax.spectra.am15g())`
- `thermal_emittance(eps, wavelengths, T, *, band=None)`: Emissivity averaged over the black-body spectrum at the temperature `T` in kelvin
- `tpv_metrics(eps_h, wavelengths, T, bandgap_wavelength, *, edge_width=0.0)`: Metrics from the hemispherical emissivity
- `tpv_spectral_efficiency(eps_h, wavelengths, T, bandgap_wavelength, *, edge_width=0.0)`: `spectral_efficiency` of `tpv_metrics`: photons above the gap count with the energy of the gap
- `TPVMetrics(spectral_efficiency, in_band_power, in_band_fraction, out_of_band_ratio)`: How well an emitter matches a cell with the band edge `bandgap_wavelength`
- `window_emissivity(eps_h, wavelengths, *, band=(8e-06, 1.3e-05), T=300.0, weighting='planck')`: Mean emissivity in the atmospheric window, weighted with the black-body spectrum or `"flat"`

## tmmax.plasmonics

Layer 4: surface plasmon resonance in prism coupling.

- `facet_transmittance(theta_ext, n_prism, *, polarization='p')`: Transmitted fraction at one uncoated facet
- `figure_of_merit(sensitivity, fwhm)`: Sensitivity over width, 1/RIU
- `find_resonance(x0, sensor, dn_sample=0.0, *, n_iter=20)`: The minimum next to `x0`
- `intensity_sensitivity(x, sensor, dn_sample=0.0)`: `dR/dn` of the sample at a fixed working point `x`
- `make_sensor(stack, *, wavelength=None, angle=None, polarization='p')`: Give the wavelength to scan the angle, or the angle inside the prism to scan the wavelength
- `phase_sensitivity(x, sensor, dn_sample=0.0)`: Change of the phase of `r` in rad per RIU at a fixed working point
- `prism_external_angle(theta_int, n_prism, *, base_angle=0.7853981633974483)`: Angle to set on the goniometer; NaN when no outside beam reaches `theta_int`
- `prism_internal_angle(theta_ext, n_prism, *, base_angle=0.7853981633974483)`: Angle of incidence on the coated base inside the prism
- `reflectance(x, sensor, dn_sample=0.0)`: `R` at the scan coordinates `x (...)`; `dn_sample` shifts the index of the sample (the exit medium)
- `Resonance(x_res, R_min, fwhm, depth, R_ref)`: Position, minimum and width of a resonance
- `resonance_metrics(x0, sensor, *, bracket, dn_sample=0.0, R_ref='local_max', n_grid=128)`: Depth and width of the dip next to `x0` inside `bracket = (low, high)`
- `resonance_sensitivity(x_res, sensor, dn_sample=0.0)`: Shift of the dip per unit of sample index, `-R_xn / R_xx`: rad per RIU or metres per RIU
- `spp_index(n_metal, n_sample)`: Effective index of the plasmon between two half-spaces, `sqrt(e1 e2 / (e1 + e2))`
- `spr_matching_angle(n_metal, n_sample, n_prism)`: Angle in the prism where the light matches the plasmon of a thick metal; the real dip lies a little lower for a thin film
- `SPRSensor(stack, fixed, scan='angle', polarization='p')`: A stack and the coordinate that is held constant: the wavelength for `scan="angle"`, the angle for `scan="wavelength"`

## tmmax.optim

Layer 4: small, pure optimisers shared by `tmmax.fit` and `tmmax.design`.

- `confidence_interval(x, cov, level=0.9)`: Two-sided interval of every physical parameter from the Student t distribution (host side)
- `CONVERGED`
- `Covariance(cov_u, cov_x, se_x, corr_x, s2, dof, rank, cond)`: Uncertainty of a least-squares fit
- `covariance(fn, params, data=None, *, space, absolute_sigma=False, rcond=None)`: Covariance at the optimum from the Jacobian of `fn` (pseudo-inverse, so rank loss does not raise)
- `DEResult(opt, population, fitness, n_evals)`: Best member and the final population
- `differential_evolution(key, fn, params0, data=None, *, space, pop_size=64, generations=200, F=0.5, CR=0.8, init='qode', strategy='current-to-best/1/bin', chunk_size=None)`: Minimise a scalar `fn(params, data)` inside the box of `space` (from `global_space`)
- `evosax_minimize(key, loss, params0, data=None, *, space, strategy='CMA_ES', popsize=64, generations=200)`: A population-based strategy of evosax by name
- `from_internal(space, u)`: Physical parameters for the internal vector `u (n_free,)`, with the structure of `params0`
- `global_space(params0, specs)`: `make_space` with `transform="box"` for every free parameter; both bounds are required
- `grid_scan(fn, params0, grids, data=None, *, space, top_k=4, chunk_size=None)`: Sum of squares of `fn` on the outer product of `grids` and its `top_k` best local minima
- `GridScan(u, cost, grid_cost)`: Best local minima of a coarse grid
- `hit_rate(result, rtol=0.001, atol=0.0)`: Fraction of the starts that ended within `rtol` of the best value
- `internal_bounds(space)`: `(lo, hi)` in internal units: finite for `box` variables, infinite for all others
- `levenberg_marquardt(fn, params0, data=None, *, space=None, max_steps=100, ftol=1e-10, xtol=1e-10, gtol=1e-10, lambda0=0.001, lambda_max=1000000000000.0, rho_min=0.0001, record_history=False)`: Minimise `sum(fn(params, data)**2)`
- `link_groups(labels)`: Map labels such as `["H", "L", "H"]` to group numbers in order of first appearance
- `lm_fit(fn, params0, data=None, specs=None, *, absolute_sigma=False, **options)`: Edge helper: build the space, compile, fit and return `(OptResult, Covariance)`
- `make_result(params, value, n_steps, status, history=None)`: Build an `OptResult` with consistent dtypes
- `make_space(params0, specs=None)`: Build the space for a pytree of parameters (host side, validates)
- `MAX_STEPS`
- `memetic(key, fn, params0, data=None, *, space, polish='lm', polish_every=20, top_k=4, polish_steps=20, pop_size=64, generations=200, F=0.5, CR=0.8, init='qode', strategy='current-to-best/1/bin', chunk_size=None)`: Differential evolution whose `top_k` best members are polished every `polish_every` generations
- `multistart(solver, fn, u0s, data=None, *, space, chunk_size=None, **solver_kw)`: Run `solver(fn, params, data, space=space, **solver_kw)` from every row of `u0s (n, n_free)`
- `MultiStartResult(best, all, order)`: All local solves and the best one
- `NON_FINITE`
- `NOT_RUN`
- `objective(terms, obs)`: `sum(weight * f)` over scalar terms plus `sum(weight * sum(r^2))` over residual terms
- `optax_lbfgs(loss, params0, data=None, *, space, steps=100, memory_size=10, record_history=False)`: Limited-memory BFGS with a zoom line search from optax
- `optax_minimize(loss, params0, data=None, *, space, optimizer=None, steps=500, learning_rate=0.01, record_history=False)`: A fixed number of steps of any optax optimiser (Adam by default)
- `optimistix_least_squares(fn, params0, data=None, *, space, rtol=1e-08, atol=1e-08, max_steps=100)`: Levenberg-Marquardt of optimistix
- `OptResult(params, value, n_steps, converged, status, history)`: `value` is the quantity that was minimised (the plain sum of squares for least squares)
- `Param(lower=None, upper=None, scale='auto', transform='auto', fixed=False, link=None)`: Description of one leaf
- `ParamSpace(lower, upper, scale, values, treedef, shapes, group, kind)`: Tables built by `make_space`
- `physical_jacobian(space, u)`: `d x / d u` with shape `(n_elements, n_free)`
- `power_mean(x, p, axis=None, *, weights=None)`: `(mean |x|^p)^(1/p)`; `p = 2` is the rms and a large `p` approaches the maximum
- `project(space, u)`: Clip the `box` variables into their bounds
- `quasi_opposite(key, x, lower, upper)`: Random point between the centre of the box and the mirror image of `x` (quasi-opposition learning)
- `random_starts(key, specs, n, *, space, scheme='uniform', log=False)`: `n` starting points inside the physical bounds, as internal vectors `(n, n_free)`
- `ravel(space, params)`: Physical parameters as one vector `(n_elements,)`
- `required_outputs(terms)`: Union of the core outputs that the terms need (static)
- `residuals(terms, obs)`: All residuals `sqrt(weight) * r` in one vector, for least-squares solvers
- `scipy_least_squares(fn, params0, data=None, *, space, method='trf', **kw)`: `scipy.optimize.least_squares` with the JAX Jacobian
- `scipy_minimize(loss, params0, data=None, *, space, method='L-BFGS-B', bounds='auto', options=None, first_step=None)`: `scipy.optimize.minimize` with JAX gradients
- `smooth_max(x, beta, axis=None, *, where=None)`: `log(sum(exp(beta x))) / beta`: between `max` and `max + log(n) / beta`
- `smooth_min(x, beta, axis=None, *, where=None)`: `-smooth_max(-x)`: between `min - log(n) / beta` and `min`
- `softplus_hinge(x, beta)`: Smooth `max(x, 0)`; at most `log(2) / beta` too large
- `STALLED`
- `status_name(code)`: Readable name of a status code (host side)
- `take(obs, angle_index, wl_index)`: Select angles and wavelengths on the two leading grid axes `(n_angles, n_wl, ...)` of every leaf
- `Term(fn, data=None, weight=1.0, needs=..., kind='scalar', index=None, name='')`: One contribution to an objective
- `to_internal(space, params)`: Internal vector of physical parameters
- `union_grid(wavelengths, angles=None, *, atol=1e-15)`: One grid that holds every target grid (host side)
- `UnionGrid(wavelengths, angles, wl_index, angle_index)`: Sorted union of several target grids and the position of every target in it
- `wrap_objective(fn)`: `fn(params, data)` as a function of internal variables: `f(u, space, data)`

## tmmax.fit

Layer 4: fit thickness, dispersion parameters and n, k to measured spectra.

- `bind(model, data)`: Attach measured data: `FitData` or a `tmmax.io.Measurement`
- `calibrated_reflectance(I_sample, I_reference, R_reference_model, *, I_dark=0.0)`: Absolute reflectance from raw counts and the calculated reflectance of the reference (often bare silicon)
- `cauchy_start(res)`: `{"d", "a", "b_um2"}`: the least-squares line `n = a + b / wavelength^2` (wavelength in micrometres)
- `chi2(residuals)`: Sum of squares of weighted residuals
- `Dataset(model, data, sample='', link=..., weight=1.0, name='')`: One measurement in a joint fit
- `dataset_chi2(result)`: `{data set: (chi-square, number of points)}`: shows which measurement disagrees
- `diagnose(result, *, corr_max=0.95, cond_max=None, rel_err_max=1.0)`: Reasons not to trust a fit
- `fft_thickness(wavelength, R, *, n_film, aoi=0.0, n_incidence=1.0, window='hann', zero_pad=8, d_min=None)`: Thickness of a transparent film from the Fourier transform of its fringes
- `FFTThickness(d, spectrum, d_axis)`: Thickness from the strongest fringe frequency
- `film_on_substrate(film, substrate, d_film, d_substrate=0.001, *, ambient='Air', exit_medium='Air', database=None)`: `ambient | film | thick substrate | exit`
- `find_branch_jumps(result, *, max_jump=0.2)`: Positions `i` where `n` changes by more than `max_jump` between points `i` and `i + 1`
- `fisher_information(forward, params, *args, sigma)`: `J^T diag(1/sigma^2) J`
- `fit_batch(residual_fn, params0, data, *, specs=None, shared=None, params_axis=None, chunk_size=64, absolute_sigma=False, **options)`: Independent fits, one per site
- `fit_sequence(residual_fn, params0, data_seq, *, specs=None, shared=None, reset_if_failed=False, absolute_sigma=False, **options)`: Fits along time: every step starts from the result before
- `FitData(wavelength, angle, y, sigma)`: Measured numbers
- `FitIssue(kind, names, value, message)`: One warning about a fit
- `FitModel(stack, bindings, start, specs, quantity, polarization, paired, regularizers, label)`: Host-side description made by `make_model`
- `FitProblem(stack, obs, reg_data, bindings, quantity, polarization, paired, reg_fns)`: A model with its measurement: a pytree whose static part is hashable
- `FitResult(opt, cov, names, model=None, problem=None, space=None)`: What a fit returns
- `fitted_stack(params, problem)`: The stack with the values of `params` put in place (pure; `problem` may also be a `FitModel`)
- `format_report(result, *, level=0.9)`: A text report for `print`
- `fringe_thickness(wavelength, R, *, n_film, aoi=0.0, n_incidence=1.0)`: Thickness from the distance between neighbouring extrema (host side); for films with two or three fringes
- `global_fit(datasets, *, specs=None, regularizers=(), **kw)`: Fit all data sets together
- `high_correlation(correlation, rho_max=0.95)`: `(P, P)` bool: pairs of parameters that the data cannot tell apart
- `identifiability_report(result, *, rho_max=0.95)`: Sentences about values that the data did not decide (host side): the prior did, or only a combination is known
- `InfoCriteria(aic, aicc, bic)`: Lower is better
- `information_criteria(chi2_value, n_data, n_params, *, sigma_known)`: AIC, AICc and BIC for Gaussian errors
- `information_criteria_of(result, *, sigma_known)`: `information_criteria` of a `FitResult`
- `jacobian(forward, params, *args)`: `d forward / d params` as `(n_data, n_params)`; `forward(params, *args)` returns any pytree of real arrays
- `joint_model(datasets, *, specs=None, regularizers=())`: Join the parameters of all data sets (host side, checks start values and limits)
- `joint_residual(params, joint)`: All residuals and the rows of the regularizers
- `joint_residual_parts(params, joint)`: The weighted residual of every data set
- `JointModel(start, specs, names)`: Host description made by `joint_model`
- `JointProblem(parts, weights, grids, reg_data, links, groups, reg_fns)`: All data sets as one pytree
- `Knots(*, wavelength_m, n, k, meta=('knots', '', '', '', 0.0, inf, None, False, (), ()))`: `n` and `k` at `wavelength_m` knots, joined by a monotone cubic
- `least_squares(model, data, *, backend='lm', scan=None, top_k=4, absolute_sigma=False, **kw)`: Fit a model to one measurement (host side)
- `list_parameters(stack)`: Every real number of the stack that can be fitted, as `{name: shape}`
- `make_model(stack, free, *, quantity='T', polarization='s', paired=False, regularizers=(), data_wavelengths=None)`: Choose which numbers of `stack` are free (host side)
- `Measured(wavelengths, values, sigma, quantity='R', polarization='u', angle=0.0, free_offset=False)`: One measured curve `values (n_wl,)` with its standard deviation `sigma`
- `parameter_table(result, *, level=0.9, absolute_sigma=None)`: Value, standard error and confidence interval of every parameter element
- `ParamRow(name, value, stderr, ci_low, ci_high, rel_err, fixed)`: One line of the parameter table, in physical units
- `pointwise_nk(stack, unknown, data, nk_start, *, quantity='T', polarization='u', strategy='parallel', n_bounds=(0.1, 10.0), k_min=0.0, batch_size=None, max_steps=100, reverse=False)`: Solve for `(n, k)` of `stack.materials[unknown]` at every wavelength of grid data
- `PointwiseResult(wavelength, n, k, sigma_n, sigma_k, corr_nk, cost, status, rank)`: Arrays `(n_wl,)`
- `predict(params, problem)`: Model values with the shape of `problem.obs.y`
- `predicted_uncertainty(forward, params, *args, sigma, rcond=1e-12)`: Standard errors that a fit to data with noise `sigma` will reach at best
- `prior(**values)`: Rows `(value - mean) / sigma` from `prior(**{"thickness[0]": (100e-9, 2e-9)})`
- `produced_stack(nominal, params)`: The design with the errors `layer`, `scale` and `dn` applied
- `QUANTITIES`
- `reduced_chi2(residuals, n_params)`: `chi2 / (N - M)`: about 1 when the model is right and `sigma` is honest
- `refine_thickness(model, data, d0, *, name='thickness[0]', halfwidth=None, n_start=41, **kw)`: Fit `model` with a thickness scan around `d0` (for example from `fft_thickness`)
- `Regularizer(fn, data=None)`: Extra residual rows `fn(params, data) -> (k,)`; `fn` must be hashable and defined once
- `residual(params, problem)`: `(model - y) / sigma` followed by the rows of the regularizers
- `RevEngResult(params, thickness, stack, names, values, standard_error, correlation, information_data, prior_share, chi2, n_data)`: `params` holds `layer (N,)`, `scale (M,)` and `dn (M,)`; `names` lists the free ones in the order of the matrices
- `reverse_engineer(nominal, measured, *, layer_sigma=0.01, scale_sigma=0.02, index_sigma=0.0, fixed_materials=(), measurement=None, max_steps=60)`: Find the produced coating near the design `nominal` (host side)
- `rmse(residuals)`: Root mean square
- `select_measurements(F_candidates, k, *, criterion='D')`: Greedy choice of `k` candidates from their information matrices `(n_candidates, P, P)` (host side)
- `sensitivity_map(forward, params, *args)`: The derivative of every output with respect to every parameter, on a last axis of length `n_params`
- `ShiftedIndex(material, dn=0.0)`: `n + dn` with unchanged `k`
- `sigma_absolute(y, sigma)`: The same `sigma` for every point
- `sigma_relative(y, relative, floor=0.001)`: `sqrt((relative |y|)^2 + floor^2)`: photometric error plus a noise floor
- `smooth_refine(result, stack, unknown, data, *, weight=100.0, quantity='T', polarization='u', k_min=0.0, **kw)`: Second stage: all wavelengths together, with a penalty `weight` on the second differences of `n` and `k`
- `smoothness(*names, weight=1.0)`: Rows `weight * second difference` of the named arrays
- `substrate_index_from_transmission(T_sub)`: Index of a transparent slab from its transmittance `T = 2 s / (s^2 + 1)`
- `swanepoel(wavelength, T, substrate_index, *, min_prominence=0.01, min_extrema=4, with_absorption=False)`: Thickness and index of a film from the maxima and minima of its transmittance
- `SwanepoelResult(wavelength, kind, T_max, T_min, n, order, d, d_std, d_first, k)`: One entry per fringe extremum, longest wavelength first
- `to_fit_data(m)`: The arrays of a measurement
- `to_material(result, *, name='pointwise')`: The solution as a tabulated material
- `top_correlations(result, *, n=5)`: The `n` strongest correlations between different parameters
- `UncertaintyPrediction(sigma, covariance, correlation, condition)`: Smallest reachable errors (Cramer-Rao bound) at the given parameters

## tmmax.design

Layer 4: design of coatings.

- `add_candidates(design, names, *, database=None)`: Make sure that the materials are in the stack and return their numbers (host side)
- `apodization(kind, x, length, *, width=0.25)`: Window from 0 to 1 over `0 <= x <= length`: `"none"`, `"gauss"`, `"hann"` or `"quintic"` (ramps of `width * length`)
- `apply_result(stack, result)`: The stack with the optimised thicknesses
- `bare_substrate(incident, substrate, *, n_max=8, database=None)`: A design without layers
- `beam_splitter_start(wavelength0, *, high, low, glass, incident=None, angle=0.7853981633974483)`: A few layers near 50 % reflectance at `angle`: a start for `refine`, not a finished design
- `best_needle(nmap, design, tset, *, n_scan=32, merit_kw=None)`: `(layer, frac, material, derivative)` of the best slot, after a finer scan of the depth in its layer
- `can_insert(design, count=1)`: Is there room for `count` more insertions? One insertion inside a layer needs two places
- `check_design(design)`: Raise if a design breaks the rules at the top of this module (host side)
- `chirped_mirror(high, low, wl_start, wl_stop, n_pairs, *, profile='linear_wavenumber', incident='Air', substrate)`: The Bragg wavelength runs from `wl_start` outside to `wl_stop` at the substrate
- `compact(design)`: Move the used layers to the front and keep their order
- `compile_targets(specs)`: Merge the grids of all targets (host side)
- `consistency_curve(merits)`: Merits from best to worst
- `custom_target(fn, value, *, wavelength, angle=0.0, tol=1.0, kind='eq', weight=1.0, polarization='u', side='front', name='custom')`: A target on `fn(spectrum, wavelengths)` of any shape, for example a colour
- `Design(stack, active)`: A coherent stack with `n_max` places and a mask of the used ones
- `design_from_lists(material_list, thickness_list, *, n_max=None, database=None)`: From the lists of the 1.x function `tmm()` (host side)
- `design_from_stack(stack, *, n_max=None)`: Wrap a coherent stack and add places up to `n_max`
- `design_report(stack, *, wavelength0, tset=None, sigma=None, names=None, angle=0.0, order='deposition')`: Numbers of a design
- `DesignFamily(designs, merit, n_layers, optical_thickness, min_thickness, kind)`: Designs with a leading axis `K`
- `DesignReport(table, media, wavelength0, n_layers, total_thickness, total_optical_thickness, thinnest, merit_total, merit_per_target, ranking)`: What a coating engineer asks for
- `DesignSpec(stack, formula, notes)`: Pass `.stack` to jitted functions
- `discretize_profile(n_of_x, x_total, n_sublayers)`: Cut a profile into sublayers of equal optical thickness: `(n_j, d_j)` with `sum(n_j d_j) = x_total`
- `double_chirped_mirror(high, low, wl_start, wl_stop, n_pairs, *, duty_start=0.1, n_apod=10, profile='linear_wavenumber', incident='Air', substrate)`: A chirped mirror whose first `n_apod` pairs also fade in the high-index share from `duty_start` to one half, which smooths the GDD
- `edge_filter(kind, periods, wavelength0, *, high, low, incident='Air', substrate, angle=0.0)`: `wavelength0` is the centre of the blocked band
- `eliminate_one(design, tset, *, merit_kw=None, refine_kw=None)`: Remove the layer that costs the least merit, join its neighbours and refine (host side)
- `equivalent_layer(period, wavelengths, angles=None, *, xi=None, polarization='s')`: Equivalent admittance and phase of a symmetric period such as `0.5L H 0.5L` (I
- `EquivalentLayer(index, phase, stopband, asymmetry)`: A symmetric period acts as one layer of this admittance and phase; every field `(n_angles, n_wl)`
- `evaluate_targets(stack, tset)`: The value of every target quantity, `(n_angles, n_wl)` each, or `(n_angles,)` after a reduction
- `expected_merit(stack, tset, error_model, key, *, n_samples=1024, batch_size=256, merit_kw=None)`: Statistics of the merit for an error model of `tmmax.manufacturing`
- `fabry_perot(wavelength0, *, mirror_pairs, cavity_order=1, cavities=1, high, low, incident='Air', substrate, angle=0.0)`: Bandpass filter with low-index cavities, `(HL)^p H 2mL H (LH)^p`, joined by one L
- `family_from_steps(designs, tset, wavelength0, *, kinds=None, merit_kw=None)`: Collect designs with the same materials (host side)
- `family_summary(family)`: The numbers as NumPy columns (host side)
- `format_report(report, *, fmt='text')`: `"text"` or `"markdown"`
- `formula_to_layers(formula, *, symbols, wavelength0, incident, substrate, written_from, angle=0.0, merge_adjacent=False)`: `(material_list, thickness_list)` for the 1.x function `tmm()`; materials must be names
- `formula_to_stack(formula, *, symbols, wavelength0, incident, substrate, written_from, angle=0.0, merge_adjacent=False, database=None)`: Build a `Stack` from a formula
- `FormulaLayers(symbols, coefficients, physical)`: Layers in the order they were written
- `fourier_synthesis(target_T, wavenumber, *, length, n_incident=1.0, n_substrate=1.5, n_start=1.8, bounds=(1.35, 2.4), q_function='Q1', n_iter=40, step=1.0, weights=None, n_x=512)`: Graded profile for a wanted transmittance `target_T` on `wavenumber` (1/m, ascending), after Verly and Dobrowolski, Appl
- `FourierResult(x_double, n, thickness, history)`: `n (n_x,)` on the doubled optical distance `x_double = 2 integral n dz`; `history` holds the rms error in T per iteration
- `gradual_evolution(start, tset, *, candidates, wavelength0, optical_thickness_max=None, max_steps=10, eliminate=True, eliminate_tol=0.05, merit_kw=None, **needle_kw)`: Grow a design layer by layer and keep every stage (host side)
- `grow(design)`: Double the number of places (host side; the next calculation compiles again)
- `gti(high, low, wavelength0, *, front_pairs, spacer_halfwaves, back_pairs, incident='Air', substrate)`: Gires-Tournois mirror: a weak front mirror, a spacer and a strong back mirror
- `herpin_triplet(n_target, phase_target, wavelength0, *, outer, inner, n_starts=16, max_steps=60, tol=None)`: Two lossless materials that act as one layer of index `n_target` and phase `phase_target` (radians) at normal incidence
- `HerpinResult(d_outer, d_inner, residual, converged)`: Triplet `outer | inner | outer`; thicknesses in metres
- `index_to_fraction(n_target, mix, wavelength0, *, n_grid=256)`: Volume fraction `f` of a two-component mixture that has the index `n_target` at `wavelength0`; clipped to 0..1
- `index_variables(n0, lower, upper)`: `(params, specs)` for `tmmax.design.refine`-style optimizers that change the index of every sublayer inside the limits
- `insert_layer(design, layer, frac, material, thickness=0.0)`: Put a layer of material number `material` into layer `layer` at the relative depth `frac`
- `layer_table(stack, wavelength0, *, names=None, angle=0.0, order='deposition')`: Layers in deposition order (the layer next to the exit medium first) or in `"stack"` order
- `LayerTable(names, thickness, optical_thickness, qwot, order)`: One row per layer
- `load_design(path, *, database=None)`: Read a file of `save_design`
- `macneille_polarizer(wavelength0, *, high, low, glass, pairs)`: Polarizing cube: every interface between H and L is at Brewster's angle
- `merge_adjacent(design)`: Join neighbouring layers of one material
- `merit(stack, tset, *, form='rms', p=2.0, beta=50.0, smooth_hinge=None, penalties=())`: Merit of a design; 0 means that every target is met
- `merit_loss(stack, tset, *, form='rms', p=2.0, beta=50.0, smooth_hinge=None, penalties=())`: What optimisers minimise: the square of the `"rms"` merit (smooth at zero), or the merit itself for the other forms
- `merit_per_target(stack, tset)`: The rms merit of every target alone
- `MeritStats(nominal, mean, std, sem, q90, n_samples)`: Merit over simulated parts
- `multistart(key, stack, targets, *, n_starts=64, top_k=8, chunk_size=16, bounds, free=None, scheme='uniform', starts=None, method='lm', merit_kw=None, max_steps=100, learning_rate=0.05, scale=None, x64='warn')`: Refine many starts and keep the best (host side; the work is one compiled call, except for `"lbfgsb"`)
- `MultistartResult(best, merits, thickness, converged)`: `best` holds the `top_k` best results on a leading axis
- `n_layers(design)`: Number of used layers
- `needle_map(design, tset, *, candidates, slots_per_layer=8, merit_kw=None)`: The needle function at `slots_per_layer` depths of every layer, at the bottom of each part, and on top
- `needle_optimize(design, tset, *, candidates, wavelength0, max_insertions=20, merit_goal=None, stop_per_nm=1e-06, max_stall=2, d_remove=1e-09, needle_start=1e-09, slots_per_layer=8, refine_kw=None, merit_kw=None)`: Insert layers until no needle lowers the merit (host side)
- `needle_step(design, tset, *, candidates, wavelength0, slots_per_layer=8, needle_start=1e-09, d_remove=1e-09, refine_kw=None, merit_kw=None)`: One insertion: find the best place, insert, refine, remove thin layers (host side)
- `NeedleMap(layer, frac, material, derivative, valid)`: One entry per slot, `(P,)`
- `NeedleResult(steps, best)`: History of `needle_optimize`; entry 0 is the refined start
- `NeedleStep(design, merit, n_layers, optical_thickness, derivative)`: Design after one insertion; stacked over the steps in `NeedleResult`
- `optical_to_physical(n, optical_thickness)`: Physical thickness of sublayers with index `n` and the given optical thickness
- `pad(design, n_max)`: Add free places
- `pareto_front(family, *, keys=('merit', 'n_layers', 'optical_thickness'))`: `(K,)` bool: designs that no other design beats in every key
- `parse_formula(formula, *, symbols=None)`: Expand a formula into its layers, in the written order
- `Penalty(kind, weight, value)`: An extra cost: `"total_thickness"` or `"optical_thickness"` above `value` (metres), or layers thinner than `value` (`"min_layer"`)
- `ProblemDef(name, description, wavelength, angle, layers, bounds, target)`: `layers` holds the outer media and one index per layer; `target` is `(quantity, kind, value, tol)`
- `PROBLEMS`
- `quarter_half_quarter(wavelength0, *, outer, middle, inner, incident='Air', substrate)`: The classic three-layer broadband antireflection coating `L 2H M`
- `quarter_wave_mirror(pairs, wavelength0, *, high, low, incident='Air', substrate, end='H', angle=0.0)`: `(HL)^pairs H`; `end="L"` leaves the last H out
- `quarter_waves(stack, wavelength0, *, angle=0.0)`: Thickness of every layer in quarter waves at `wavelength0`
- `quintic_step(t)`: `10 t^3 - 15 t^4 + 6 t^5` between 0 and 1, constant outside; slope and curvature vanish at both ends
- `qw_edges(wavelength0, n_high, n_low, *, order=1)`: Short and long wavelength edge of the stop band at `wavelength0`, for layers of `order` quarter waves (odd)
- `qw_stopband_halfwidth(n_high, n_low)`: Half-width of the stop band of an infinite quarter-wave stack in `g = wavelength0 / wavelength`
- `qwot_to_thickness(coefficients, wavelength0, q_re)`: Physical thickness of `coefficients` quarter waves; `q_re = Re(sqrt(N^2 - xi^2))`
- `random_starts(key, stack, n, *, free=None, bounds, scheme='uniform', jitter=0.1)`: `n` start designs with thicknesses `(n, N)`
- `refine(stack, targets, *, method='lbfgsb', free=None, bounds=(0.0, None), scale=None, merit_kw=None, max_steps=200, learning_rate=0.05, x64='warn')`: Improve the thicknesses of a design (host side)
- `remove_thin(design, d_min)`: Drop layers up to `d_min` metres, then merge the neighbours
- `reoptimize_remaining(produced, n_deposited, targets, **refine_kw)`: Refine the layers that are not deposited yet
- `residual_vector(stack, tset)`: Weighted residuals `(K,)` whose sum of squares is `merit(form="rms")**2`
- `reverse(design)`: Turn the order of the layers around; the outer media stay
- `robust_merit(stack, tset, error_model, key=None, *, risk='mean_std', lam=1.0, alpha=0.9, n_samples=32, batch_size=32, merit_kw=None)`: One number for a design under production errors
- `robust_refine(stack, tset, error_model, key, *, risk='mean_std', lam=1.0, alpha=0.9, n_samples=32, n_rounds=5, steps_per_round=30, n_validate=4096, free=None, bounds=(0.0, None), merit_kw=None)`: Minimise `robust_merit` (host side, L-BFGS-B)
- `RobustResult(stack, value, nominal, validation, last)`: `validation` uses fresh random parts that the optimiser never saw
- `rugate_profile(x, *, n_avg, n_amp, wavelength0, n_periods, phase=0.0, window='quintic', window_width=0.25, n_incident=None, n_substrate=None, match_length=None)`: Index at the optical distance `x`: a windowed sine around `n_avg` with optional quintic ramps to the outer media
- `save_design(path, stack, *, fmt=None, wavelength0=None, names=None, meta=None)`: Write a design
- `select_design(family, *, merit_max=inf, n_layers_max=inf, optical_thickness_max=inf, min_thickness_min=0.0)`: Number of the best design inside the limits, or -1. Pure
- `single_layer_ar(wavelength0, *, material, incident='Air', substrate)`: One quarter wave
- `spectral_target(quantity, wavelength, value, *, tol=0.01, angle=0.0, polarization='u', kind='eq', weight=1.0, reduce='none', side='front', name=None)`: One target (host side)
- `stack_to_formula(stack, *, symbols=None, wavelength0, angle=0.0, digits=3, detect_periods=True, written_from='incident')`: The formula of a stack
- `Target(wl_index, angle_index, value, tol, weight, quantity, polarization, kind, reduce, side, name, fn=None)`: A target with integer positions in the shared grid
- `target_from_points(quantity, points, *, n, **kw)`: A target along straight lines through `(wavelength_m, value, tol)` corners, sampled at `n` wavelengths
- `target_residuals(stack, tset, *, smooth_hinge=None)`: `(residual, weight)` of every target in units of its tolerance
- `TargetSet(wavelengths, angles, targets)`: All targets and the grid that holds all of them
- `TargetSpec(quantity, wavelength, angle, value, tol, weight, polarization, kind, reduce, side, name, fn=None)`: One target as written by the user (host side)
- `to_lists(design, names=None)`: `(material_list, thickness_list)` of the used layers (host side)
- `total_optical_thickness(design, wavelength0)`: Sum of `Re(n) d` in metres at `wavelength0`
- `total_thickness(design)`: Sum of the thicknesses in metres
- `v_coat(wavelength0, *, high, low, incident='Air', substrate)`: Two layers, low index outside, with zero reflectance at one wavelength
- `write_report(path, report, *, fmt=None)`: Write a report as text, or as markdown for `.md`

## tmmax.manufacturing

Layer 4: production errors, tolerances and yield.

- `AbsoluteNormal(sigma_m)`: Independent errors in metres
- `AbsoluteUniform(half_width_m)`: Independent errors in metres between `-half_width_m` and `+half_width_m`
- `admittance_update(bc, eta, delta)`: Grow a layer of admittance `eta` and phase `delta` on the pair `bc = (B, C)`; a bare substrate is `(1, eta_exit)`
- `aging_fill(t, f_inf, tau)`: Water content after the time `t` in air: `f_inf (1 - exp(-t / tau))`
- `apply_environment(stack, state, *, props=None, alpha_substrate=0.0)`: Temperature and moisture together
- `area_yield(passed, *, pixel_mask=None)`: Fraction of the area `(..., ny, nx)` that is good
- `center_wavelength_shift(spectrum_fn, wavelength, T0, *, feature='peak')`: `d lambda / dT` in m/K of a peak (or of an edge at its present level) near `wavelength`
- `Chart(d_cum, signal, layer, d_layer)`: Signal during the whole run, in deposition order
- `check_error_model(model, nominal, material_ids=None)`: Raise on negative sizes, wrong lengths and errors that look like percent or nanometres (host side)
- `check_mc_memory(observable, nominal, *, n_samples, batch_size=256, quantiles=(0.05, 0.5, 0.95), return_samples=False, data=None, limit_bytes=1073741824)`: Bytes of the stored results (host side); warns above `limit_bytes`
- `check_plan(stack, plan, *, tolerance=0.1)`: Problems of a plan in words (host side): layers without a turning point near their end, or levels in a flat part of the signal
- `check_spec(wavelengths, angles, windows)`: Raise if a window contains no wavelength of the grid or asks for an angle that is not calculated (host side)
- `check_time_resolution(holder, source, xy_grid, **kw)`: Largest change of the map when `n_time` doubles (host side)
- `clear_aperture_radius(passed, xy_grid, center=(0.0, 0.0))`: Radius in metres of the largest circle around `center` without a failing pixel (its distance to the nearest one)
- `Compose(models)`: Several error sources together
- `ControlResult(thickness, index_scale=None, log=())`: What a thickness control delivers: thicknesses at the reference point and, optionally, what it saw
- `DepositionResult(thickness_maps, reference_thickness, index_dn, index_dk, log)`: One coated part
- `directional_shift(observable, thickness, direction, *, data=None)`: First-order change for the thickness change `direction (N,)` in metres: `J @ direction` without `J`
- `Dome(radius, center_height, spin=True, n_time=256)`: Concave sphere of `radius` around `(0, 0, center_height)` facing the source; the part coordinates are its x and y
- `EnvState(delta_T=0.0, temperature_K=None, fill_fraction=None)`: State of the environment of a filter: temperature change, temperature and filling of the pores
- `error_covariance(model, nominal, material_ids=None, deposition_order='from_exit')`: Covariance `(N, N)` of the thicknesses in m^2, to first order in the errors
- `fabricated_response(stack, result, wavelengths, angles=None, *, polarization='s', chunk_size=256, reducer=None)`: Spectrum of every pixel of a simulated part (see `spatial_map`)
- `feature_wavelength_map(curve, wavelengths, *, feature='peak', edge='rising', level=0.5, relative=False)`: Wavelength of a spectral feature of `curve (..., n_wl)`; NaN where it is not inside the grid
- `fill_state(stack, fill)`: Set the water content of every `PorousFilm` of the stack
- `find_extremum(d_grid, signal, *, order=1)`: `(thickness, signal)` of the `order`-th turning point of a sampled curve, refined with a parabola; NaN when there is none
- `flux(p, normal, source, *, mask=None)`: Arrival rate `(...,)` at the points `p (..., 3)` with unit normals `normal`
- `GlobalScale(sigma)`: One relative error for all layers of a run
- `IndependentErrors(model)`: Control with random errors from an error model of this package (quartz crystal, time)
- `IndexObservable(stack, wavelengths, angles=None, polarization='s', n_sub=1)`: `IndexParams -> Spectrum` for a stack from `prepare_index_stack` (same `n_sub`)
- `IndexParams(d, dn, dk, grad=0.0, materials=None)`: One produced part: thicknesses and relative index errors per slot, index gradient per layer
- `Inhomogeneity(sigma_grad)`: A linear index gradient through each layer: relative change from top to bottom, standard deviation
- `JointErrors(thickness, index, active, material_ids=None, deposition_order='from_exit')`: Thickness and index errors together, for `monte_carlo` with an `IndexObservable`
- `layer_sensitivity_ranking(jac, sigma, *, reduce='rms', band_mask=None)`: Order the layers by the error each one causes, over all points or those in `band_mask`
- `layer_thickness_maps(layer_thickness, material_ids, maps_per_material)`: `(N, ny, nx)` metres: the thickness of each layer at the reference point times the map of its material
- `LayerIndexNoise(sigma_n, sigma_k=0.0)`: An error per layer
- `level_crossing(d_grid, signal, level, *, order=1)`: Thickness where the sampled curve crosses `level` for the `order`-th time; NaN when it does not
- `linear_error_std(jac, covariance)`: Standard deviation `sqrt(diag(J C J^T))` for a thickness covariance `(N, N)`
- `Mask(polygon, z)`: Convex blocker with the outline `polygon (M, 2)` in counter-clockwise order at the height `z`
- `material_maps(holder, sources, xy_grid, **kw)`: One map per source, `(n_sources, ny, nx)`: every material has its own crucible
- `MaterialIndexOffset(sigma_n, sigma_k=0.0)`: One relative error of n and k per material slot and run
- `MaterialScale(sigma)`: One relative error per material and run, shared by all its layers: the tooling factor
- `MCResult(nominal, mean, std, sem, mad, quantiles, levels, samples, thickness, n_samples)`: Statistics of an observable; every field has its structure
- `monitor_signal(bc, eta_in, eta_exit, quantity)`: Reflectance or transmittance from `(B, C)`
- `MonitorConfig(wavelength, angle=0.0, polarization='s', quantity='T', side='front')`: One monitor
- `MonitoredControl(plan, conditions)`: Optical monitoring as the `control` of a `Process`
- `monitoring_chart(stack, monitor, *, points_per_layer=200, grid_factor=1.0)`: Signal of the whole run
- `monitoring_curve(stack, layer, d_grid, monitor, *, n_deposited=None)`: Signal `(P,)` while `layer` grows through the thicknesses `d_grid`
- `MonitorPlan(wavelength, angle=0.0, threshold=0.0, strategy='turning_point', quantity='T', polarization='s', chip_start=(), grid_points=400, grid_factor=1.8)`: How every layer is stopped
- `monte_carlo(observable, nominal, error_model, key, *, n_samples, batch_size=256, data=None, material_ids=None, deposition_order='from_exit', quantiles=(0.05, 0.5, 0.95), return_samples=False, sample_offset=0, remat=False)`: Statistics of `observable(thickness)` over random production errors
- `monte_carlo_spectrum(stack, wavelengths, angles, error_model, key, *, n_samples, polarization='s', batch_size=None, **kw)`: `monte_carlo` of R, T and A of a stack; material numbers come from its layout
- `ParamOffset(sigma)`: Relative errors of the numbers inside the materials: a pytree shaped like `stack.materials`
- `part_grid(size, n, *, height=None)`: Pixel centres `(ny, n, 2)` of a rectangular part of the width `size` (and `height`) in metres, centred on zero
- `partial_stack(stack, layer, d_grow, *, n_deposited=None)`: The coating while `layer` has the thickness `d_grow`: later layers have thickness 0 and earlier ones are complete
- `Planetary(main_radius, height, tilt=0.0, gear_ratio=2.3, n_time=2048, n_rev=1)`: The part circles at `main_radius` and spins `gear_ratio` times per main turn relative to its arm; `tilt` leans it towards the axis
- `PointSource(position=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), exponent=1.0)`: Evaporation source; `exponent` 1 is a small flat source (Knudsen), 0 a point that emits evenly
- `PorousFilm(solid, packing_density, fill_fraction=0.0, fluid=1.333, model='linear')`: A film with the solid fraction `packing_density` whose pores hold `fluid` up to `fill_fraction`
- `prepare_index_stack(stack, *, split=None, n_sub=1)`: Give layers their own material slots so that their index can change alone (host side)
- `Process(control, uniformity=None, index_errors=None)`: `control` has `run(key, stack) -> ControlResult`; `index_errors` is a `MaterialIndexOffset` or `None`
- `ProcessModel(process, stack, xy_grid)`: Error model for `monte_carlo`: the observable receives a `DepositionResult` instead of a thickness vector
- `quartz_crystal_errors(*, tooling_sigma_rel, noise_sigma_m)`: A quartz balance: one tooling error per material and run, plus reading noise in metres per layer
- `RankResult(score, order)`: `order` lists the layers with the most harmful errors first
- `RateDrift(sigma, rho)`: Relative errors that change slowly during the run: correlation `rho**lag` in deposition order
- `relative_thickness_map(holder, source, xy_grid, *, mask=None, reference_xy=(0.0, 0.0), pixel_chunk=1024)`: Thickness on `xy_grid (ny, nx, 2)` relative to the point `reference_xy` where the thickness is controlled
- `RelativeNormal(sigma)`: Independent relative errors, for example 0.01 for 1 %
- `RelativeUniform(half_width)`: Independent relative errors between `-half_width` and `+half_width`
- `RunConditions(signal_noise=0.0, chip_offset=0.0, overshoot_mean=0.0, overshoot_sigma=0.0, index_dn=None, folded=False)`: Imperfections of a run
- `RunResult(thickness, signal, index_scale)`: One simulated run with monitoring: thicknesses, signal and index scale
- `sample_index_offsets(model, key, *, n_samples, n_slots, active=None, sample_offset=0)`: `(dn, dk)` of shape `(n_samples, n_slots)`
- `sample_thicknesses(model, key, nominal, *, n_samples, material_ids=None, deposition_order='from_exit', clip_min=0.0, sample_offset=0)`: `(n_samples, N)` produced thicknesses in metres
- `ScalarLimit(key, lower=-inf, upper=inf)`: Limits on one entry of an observable that returns a dict or a NamedTuple
- `ScaledNK(material, dn=0.0, dk=0.0)`: A material with relative index errors: `n (1 + dn) + i k (1 + dk)`
- `second_order_mean_shift(observable, thickness, sigma=None, *, covariance=None, data=None)`: Expected change of the mean, `0.5 tr(H C)`: errors lower a maximum even when every first derivative is zero
- `self_compensation_ratio(runs, stack, merit, key, *, n_uncorrelated=None)`: Mean change of `merit(thickness)` in the runs over the change from independent normal errors with the same rms per layer
- `SelfCompensation(ratio, mean_correlated, mean_uncorrelated)`: Comparison of correlated with independent thickness errors
- `simulate_deposition(stack, process, key, *, xy_grid)`: Thickness of every layer at every point `xy_grid (ny, nx, 2)` of a part
- `simulate_monochromatic_run(stack, plan, conditions, key)`: One run
- `simulate_runs(stack, plan, conditions, key, *, n_runs, chunk_size=64)`: Many runs; every field gets a leading axis `n_runs`
- `smooth_yield(inner, nominal, error_model, key, windows, wavelengths, *, angles=None, n_samples, temperature, batch_size=256, **kw)`: A yield with a useful gradient
- `spatial_map(stack, thickness_maps, wavelengths, angles=None, *, polarization='s', chunk_size=256, reducer=None)`: Spectrum of every pixel of `thickness_maps (N, ny, nx)`: leaves `(ny, nx, n_angles, n_wl)`
- `spec_margins(output, wavelengths, windows, angles=None)`: Distance to the nearest limit for every checked value, `(n_values,)`; negative means out of spec
- `SpecObservable(inner, wavelengths, angles, windows, temperature=None)`: 1 for a good part and 0 for a bad one; with `temperature` a smooth step of that width in units of the quantity
- `SpectrumObservable(stack, wavelengths, angles=None, polarization='s')`: `thickness (N,) -> Spectrum` of a stack
- `SpecWindow(wl_min, wl_max, lower=0.0, upper=1.0, quantity='T', angle=0.0)`: `lower <= quantity <= upper` for all wavelengths in the window (metres) at one angle (radians)
- `StaticHolder(height, spin=True, n_time=256)`: Flat part at `height` above the source plane, centred on the axis; `spin` turns it about its centre
- `thermal_stack(stack, props, *, alpha_substrate, delta_T, temperature_K=None)`: The stack `delta_T` above the temperature at which its thicknesses are stated
- `thermal_strain_z(props, material_ids, alpha_substrate, delta_T)`: Relative change of the thickness of every layer, `(N,)`
- `ThermalFilmProps(alpha, poisson)`: Expansion of the films, one entry per material slot of the stack
- `thickness_jacobian(observable, thickness, *, data=None, relative=False, mode='fwd')`: `d observable / d thickness` per metre, on a last axis `(..., N)`
- `time_monitoring_errors(*, rate_sigma_rel, rate_drift_rho=0.0, shutter_delay_sigma_s=0.0, rate_m_per_s=0.0)`: A timer: the rate drifts slowly, and the shutter adds `delay * rate` to every layer
- `turning_point_thickness(Y, eta, q, wavelength, order=1)`: Thickness of the `order`-th extremum of the signal of a lossless layer growing on the admittance `Y = C / B`
- `Uniformity(holder, sources, mask=None, reference_xy=(0.0, 0.0))`: Geometry of the chamber
- `uniformity_metrics(rel_map, pixel_mask=None)`: Spread of a map `(..., ny, nx)` over the area where `pixel_mask` is true
- `UniformityStats(minimum, maximum, mean, rms, pm_percent)`: Extremes, mean, rms and the usual "+- percent" number of a map
- `vacuum_to_air(stack, f_air=1.0)`: The stack in the chamber (empty pores) and in use
- `wilson_interval(p, n, confidence=0.95)`: Wilson score interval of a fraction `p` from `n` trials
- `with_ambient(stack, ambient=1.0)`: Replace the incidence medium, for example by the vacuum of the chamber (host side)
- `with_index_offsets(stack, dn, dk)`: Set the relative errors `(n_slots,)` of a prepared stack
- `yield_estimate(inner, nominal, error_model, key, windows, wavelengths, *, angles=None, n_samples, batch_size=256, confidence=0.95, **kw)`: Yield of `inner(thickness)` (for example a `SpectrumObservable`) against `windows`
- `YieldResult(yield_, lo, hi, n)`: Fraction of good parts and its confidence interval

## tmmax.sheets

Layer 4: atomically thin conductors as sheets on interfaces, not as layers with an invented thickness.

- `graphene_coefficients(n_i, n_j, q_i, q_j, k0, params, *, polarization)`: Interface rule for `spectrum(..., interface_fn=graphene_coefficients, interface_params=graphene_params(...))`
- `graphene_conductivity(photon_eV, *, mu_c_eV, tau_s, temperature_K, nodes, weights)`: Sheet conductivity in units of `SIGMA_0 = e^2 / (4 hbar)` at a photon energy in eV
- `graphene_params(n_layers, at, *, mu_c_eV, tau_s=1e-13, temperature_K=300.0, sheets=1, n_quad=128)`: Put graphene on the interfaces `at` of a stack with `n_layers` layers (host side)
- `GrapheneParams(mu_c_eV, tau_s, temperature_K, layers, nodes, weights)`: One entry per interface, `(N+1,)`; `nodes` and `weights` belong to the frequency integral
- `sheet_coefficients(n_i, n_j, q_i, q_j, k0, params, *, polarization)`: Fresnel coefficients of an interface that carries a surface current `J = sigma E` (T
- `sheet_params(n_layers, at, sigma_S)`: Sheets of constant conductivity in siemens on the interfaces `at` (host side); use with `core.sheet_coefficients`
- `SheetParams(sigma_t)`: Conducting sheets on the interfaces: `sigma Z0`, dimensionless, `(N+1,)`, 0 where there is none
- `SIGMA_0`
- `Z0`

## tmmax.roughness

Scatter from rough interfaces.

- `check_roughness(sigma, wavelength, thickness=None, *, n_max=1.0)`: Reasons why a roughness is outside the theory (host side): it needs heights well below the wavelength and the layer thickness
- `rough_coefficients(n_i, n_j, q_i, q_j, k0, params, *, polarization)`: Fresnel coefficients with the loss of specular light at rough interfaces
- `RoughParams(sigma, model='nevot_croce', t_factor=True)`: Rms roughness of the interfaces in metres, `(N+1,)`; 0 is a smooth interface
- `tis_estimate(R0, sigma, wavelength, theta=0.0, *, n_incident=1.0)`: Total integrated scatter of one surface, `R0 [1 - exp(-(4 pi sigma n cos(theta) / lambda)^2)]` (H

## tmmax.profiles

Layers whose index changes with depth, cut into thin slices.

- `discretization_error(fn, n_sublayers, *, order=2)`: `(value, error)` of `fn(K)` from two runs, with `K` and `2 K` slices (host side)
- `discretize_index(profile, thickness, n_sublayers, *args, **kw)`: `(n (K,), d (K,))` for `profile(z, *args)` with `z` from 0 (top) to 1, evaluated in the middle of each slice
- `erf_profile(z, n_start, n_end, *, centre=0.5, width=0.1)`: Interdiffusion: an error function with standard deviation `width` around `centre`, both in units of the layer
- `exponential_profile(z, n_start, n_end)`: `n_start (n_end / n_start)^z`
- `graded_stack(layers, thickness, *, incident=1.0, exit=1.0)`: A stack of slices
- `linear_profile(z, n_start, n_end)`: Straight line for `z` from 0 to 1
- `mixture_layers(a, b, fraction, *, model='bruggeman', host=0)`: `K` mixtures with a volume fraction `fraction (K,)` of `b`
- `richardson_extrapolate(value_k, value_2k, *, order=2)`: A better value from `K` and `2 K` slices, and the size of the error that is left in the second one
- `sinusoidal_profile(z, n_avg, amplitude, n_periods, phase=0.0)`: `n_avg + amplitude sin(2 pi n_periods z + phase)`
- `slice_midpoints(length, n_sublayers)`: Centres and widths of `n_sublayers` equal slices of `length`
- `stack_from_nk(columns, thickness, wavelengths, *, incident=1.0, exit=1.0)`: A stack from index columns `(n_wl, K)` on a wavelength grid
- `sublayers_for_tolerance(fn, tol, *, start=8, max_sublayers=1024)`: Smallest tested number of slices whose error is below `tol` (host side)

## tmmax.interlayers

Roughness and intermixing as thin mixed layers, the usual picture in ellipsometry.

- `graded_interface(a, b, *, sigma, n_sublayers, width_in_sigma=3.0, model='bruggeman')`: `(materials, thickness)` of `n_sublayers` slices for an error-function interface with rms width `sigma` in metres
- `insert_layers(stack, position, materials, thickness)`: Put coherent layers in front of layer `position` (0 = on top, `stack.n_layers` = next to the exit medium)
- `intermix_layer(a, b, *, fraction=0.5, model='bruggeman')`: A mixture with the volume fraction `fraction` of `b`
- `roughness_layer(material, *, ambient=None, void_fraction=0.5, model='bruggeman')`: Half material, half ambient: the common model of a rough surface
- `void_fraction(layer)`: Volume fraction of the last component
- `with_roughness(stack, thickness, *, void_fraction=0.5, model='bruggeman')`: Add a rough top surface: a layer of the given thickness that mixes the first layer with the incidence medium

## tmmax.plot

Layer 5: pictures of results.

- `plot_ab_plane(Lab, *, ax=None, tolerance_ellipses=None)`: Points in the a*b* plane; `tolerance_ellipses` holds one `2 x 2` covariance (or one per point), drawn at one sigma
- `plot_absorption_map(profile, wavelengths, *, angle_index=0, vmin=None, vmax=None, ax=None)`: Absorption density over depth (nm) and wavelength (nm)
- `plot_chromaticity_diagram(xy=None, *, ax=None, observer='CIE1931_2', gamut='sRGB', trajectory_labels=None)`: Spectral locus, an RGB triangle and the points or the path `xy (n, 2)` (the first columns of `xyY` also work)
- `plot_color_map(chart, *, ax=None, extent_units='nm')`: Two-dimensional chart: two thicknesses, or a thickness and an angle (radians, shown in degrees)
- `plot_color_strip(chart, *, ax=None, tick_every=None, mark_out_of_gamut=True, labels=None)`: One-dimensional chart (`tmmax.color.color_vs_thickness`) as a strip; dots mark colours outside the RGB gamut
- `plot_current_losses(losses, *, layer_labels, angle_index=0, unit='mA/cm2', ax=None)`: Horizontal bars of the collected current and of every loss (`tmmax.pv.current_loss_breakdown`)
- `plot_dispersion_map(wavelengths, xi, values, *, branches=None, light_lines=None, axes='xi_wl', label=None, ax=None)`: Map of `tmmax.experimental.modes.dispersion_map`, `(n_xi, n_wl)`
- `plot_field_profile(profile, *, layer_labels, quantity='intensity', wavelength_index=0, angle_index=0, unit='nm', ax=None)`: `|E|^2`, absorption density or power flux of `tmmax.fields.field_profile` against the depth
- `plot_generation(gen, *, layer_labels, angle_index=0, unit='cm^-3 s^-1', log=True, ax=None)`: Generation rate of `tmmax.pv.generation_rate` against the depth
- `plot_layer_absorption(absorption, wavelengths, *, layer_labels, active_layers=(), angle_index=0, stacked=True, ax=None, wavelength_unit='nm', colors=None)`: Reflection, absorption of every layer and transmission against the wavelength
- `plot_layer_ranking(rank, *, layer_labels=None, ax=None, top=None)`: Bars of `layer_sensitivity_ranking`, the most critical layer first
- `plot_layer_values(thickness, values, *, ax=None, cmap='hot', norm=None, colorbar=True, colorbar_label='Distribution Value', title=None, figsize=(10, 6))`: Colour every layer by one number (a mean field, an absorbed fraction, a sensitivity)
- `plot_mc_envelope(wavelengths, mc, *, quantity='R', angle_index=0, ax=None, show_samples=0, unit='nm')`: Nominal spectrum, mean and the outermost pair of quantiles of `tmmax.manufacturing.monte_carlo`
- `plot_nk(materials, wavelength_m=None, *, x='wavelength', log_k=False, ax=None, wavelength_unit='nm', n_points=400)`: `n` (solid, left axis) and `k` (dashed, right axis) of materials or material names
- `plot_sensitivity_map(wavelengths, jac, *, layer_labels=None, relative=False, angle_index=0, ax=None, cmap='RdBu_r')`: `dR/dd` of every layer, `jac (n_angles, n_wl, N)`, on a colour scale that is symmetric about zero
- `plot_spectrum(wavelengths, result, *, quantities=('R', 'T'), angle_index=0, ax=None, wavelength_unit='nm', labels=None)`: Lines of `result.R`, `.T`, `.A` (`(n_angles, n_wl)`) or of the entries of a dict, for one angle
- `plot_spectrum_map(wavelengths, angles, values, *, ax=None, cmap='viridis', vmin=0.0, vmax=1.0, wavelength_unit='nm', label='R')`: `values (n_angles, n_wl)` as an image; `angles` in radians, shown in degrees
- `plot_stack(thickness, materials, *, material_set=None, ax=None, label_min_fraction=0.05, thickness_unit='nm', figsize=(8, 4))`: Layers as a stacked bar with a material legend; `thickness` in metres, the first layer at the bottom
- `plot_swatches(colors, *, names=None, ax=None, show_lab=False)`: Colour patches side by side
- `plot_thickness_maps(maps, *, layers=None, extent=None, ncols=3, share_scale=False, cmap='viridis')`: Thickness maps `(ny, nx, N)` of a coated part, one panel per layer; `extent` in metres
- `plot_yield_histogram(values, *, limits=None, yield_result=None, bins=50, ax=None)`: Histogram of one number per part with its specification `limits=(low, high)` (`None` for an open side)

## tmmax.plots

- `plot_layer_distribution(_thicknesses, _distribution, filename=None)`: Colours the layers of a multilayer thin film structure by a user-given array
- `plot_material_and_thicknesses(_thicknesses, _material_distribution, _material_set, filename=None)`: This function creates a plot that visualizes the material distribution and corresponding layer thicknesses in a multilayer thin film structure

## tmmax.compat.tmm

Drop-in replacement for Byrnes' `tmm` 0.2.0, computed by `tmmax.core`.

- `absorp_in_each_layer(coh_tmm_data)`: Absorbed fraction per medium: `[R-like part before the stack, layers..., T]`; the sum is 1
- `ByrnesResult`: The result dictionary; every key of Byrnes' result is present
- `coh_tmm(pol, n_list, d_list, th_0, lam_vac)`: Coherent stack
- `coh_tmm_reverse(pol, n_list, d_list, th_0, lam_vac)`: The same stack with light from the other side; `th_0` is still the angle in the first medium
- `ellips(n_list, d_list, th_0, lam_vac)`: `psi` and `Delta` in radians with Byrnes' sign: `Delta = angle(-rp / rs)`
- `find_in_structure(d_list, distance)`: `[layer, depth in the layer]` for finite thicknesses; layer -1 lies in front of the first one
- `find_in_structure_with_inf(d_list, distance)`: `[layer, depth in the layer]` for a list that starts and ends with `inf`; 0 is the first interface
- `inc_absorp_in_each_layer(inc_data)`: Absorbed fraction in every medium of an `inc_tmm` result, coherent layers included; the last entry is `T`
- `inc_tmm(pol, n_list, d_list, c_list, th_0, lam_vac)`: Stack with incoherent (`"i"`) and coherent (`"c"`) layers
- `layer_starts(d_list)`: Position of the top of every medium: `-inf, 0, d_1, d_1 + d_2, ...`
- `position_resolved(layer, distance, coh_tmm_data)`: Poynting vector `poyn`, absorbed power per length `absor` and field `Ex Ey Ez` at one depth
- `unpolarized_RT(n_list, d_list, th_0, lam_vac)`: Average of the s and p results

## tmmax.core

Layer 0 of the package: pure transfer-matrix kernels.

- `absorptance(res, *, back=False)`: `1 - R - T` (or the back-side pair)
- `average_polarization(pair)`: Average the powers of s and p
- `check_outputs(outputs, implemented=...)`: Validate a static `outputs` set at trace time and return it
- `coherent(nk, thickness, wavelength, xi, *, q0=None, interface_params=None, chunk_size=None, paired=False, **static)`: Solve an all-coherent stack on a grid of angles and wavelengths
- `coherent_point(nk, thickness, wavelength, xi, *, q0=None, interface_params=None, polarization='s', outputs=..., interface_fn=..., remat=False, return_info=False, combine='scan')`: Solve one `(wavelength, xi)` point of an all-coherent stack
- `CoreResult(r, t, R, T, r_back=None, t_back=None, R_back=None, T_back=None, layers=None, info=None)`: One polarization
- `estimate_memory(n_angles, n_wl, n_layers, dtype=..., grad=False, chunk_size=None)`: Rough peak temporary memory in bytes (about +-50 %) of one coherent solve
- `evaluate(point_fn, args, wl_idx, ang_idx, *, chunk_size=None)`: Evaluate `point_fn(args, i_wl, i_angle)` for every index pair
- `fresnel_coefficients(n_i, n_j, q_i, q_j, k0, params=None, *, polarization)`: Fresnel coefficients in q-form (no angle, no division by `eps`), Byrnes signs
- `incoherent(nk, thickness, wavelength, xi, *, q0=None, interface_params=None, chunk_size=None, paired=False, **static)`: Grid (or paired) version of `incoherent_point`; layouts as in `coherent`
- `incoherent_point(nk, thickness, wavelength, xi, *, incoherent, q0=None, interface_params=None, polarization='s', outputs=..., interface_fn=..., remat=False, n_orders=None, combine='scan')`: Solve one point of a stack with coherent groups and incoherent layers
- `IncoherentIntensities(V, W, W_bot, P, A, F, B, groups=None, loop=None)`: Powers inside the stack per unit incident power; `K` incoherent layers, `K + 1` groups
- `IntensityElement(R, T, Rb, Tb)`: Power reflectance and transmittance from the front (`R, T`) and from the back (`Rb, Tb`)
- `InterfaceCoeffs(r_ij, t_ij, r_ji, t_ji)`: Amplitude coefficients, one entry per interface: `i` is above, `j` is below
- `LayerAmplitudes(q, v=None, b=None, gamma=None, v_back=None, b_back=None)`: Field amplitudes inside the stack; `N` layers, `N + 2` media
- `normal_q(nk, xi, *, q0=None)`: Normal wavevectors `q_j = kz_j / k0` of all media, `(..., N+2)` complex
- `normalize_polarization(pol)`: Return the canonical polarization name; `"unpolarized"` is an alias of `"u"`
- `OUTPUT_NAMES`
- `point_diagnostics(nk, q, xi, k0, thickness, R, T, *, in_range=None, loop=None)`: Diagnostics of one `(wavelength, xi)` point from the arrays of the kernel
- `q0_from_angle(n_in, theta)`: `n_in * cos(theta)`, computed directly so that grazing angles keep their precision
- `reverse_stack(nk, thickness)`: Flip the layer axis: the same stack seen from the exit side (same `xi`)
- `stack_interfaces(nk, q, k0, *, polarization, interface_fn=..., interface_params=None)`: Coefficients of the `N+1` interfaces of a stack with media `nk, q (..., N+2)`
- `STATIC_ARGNAMES`
- `suggest_chunk_size(budget_bytes, n_layers, dtype=..., grad=False)`: Largest `chunk_size` whose estimated memory stays below `budget_bytes`
- `to_grid(tree, n_angles, n_wl)`: Reshape the leading axis of every leaf to `(n_angles, n_wl)`
- `unpolarized(pair)`: Average the powers of s and p
- `xi_from_angle(n_in, theta)`: `n_in * sin(theta)`: the conserved in-plane wavevector for an angle in radians

## tmmax.roots

Roots of small functions with a fixed number of steps, so that they can be mapped and differentiated.

- `bisect_scan(f, lo, hi, params, *, n_iter=60)`: Real root between `lo` and `hi`; NaN when `f` has the same sign at both ends
- `newton_scan(f, x0, params, *, n_iter=20, max_step=None)`: Newton's method for the scalar equation `f(x, params) = 0` (holomorphic in `x` if `x0` is complex)
- `root_implicit(f, solver, x0, params)`: `solver(f, x0, params)` with the gradient of the implicit function theorem: exact at the root and cheap, whatever the solver does

## tmmax.experimental.active

Media with optical gain: `k < 0` amplifies.

- `check_gain_placement(stack, wavelengths)`: Raise if a gain medium is in front of the stack, or behind it without `allow_gain` in its meta data (host side)
- `cold_cavity_resonances(stack, wavelengths, *, xi=0.0, polarization='s', n_max=8)`: Wavelengths of the strongest transmission peaks on the grid, `(n_max,)` with NaN in unused places: starting points for the threshold
- `gain_from_k(k, wavelength)`: Intensity gain in 1/m, positive for `k < 0`
- `GainMedium(*, host, g_per_m, meta=('gain medium', '', '', '', 0.0, inf, None, True, (), ()))`: A host material plus a wavelength-independent gain `g_per_m`
- `k_from_gain(g, wavelength)`: Extinction coefficient of an intensity gain `g` in 1/m; negative for gain
- `lasing_threshold(stack, active, *, wavelength_guess, gain_guess=0.0, xi=0.0, polarization='s', n_iter=40, tol=1e-09)`: Smallest-step Newton search from a cold-cavity resonance (double precision needed)
- `ThresholdResult(gain, wavelength, residual, converged)`: Threshold gain (1/m) and wavelength (m), the size of the residual, and whether the search converged
- `with_gain(host, g_per_m)`: Add an intensity gain in 1/m to a material (`1e4` is 100 per cm)

## tmmax.experimental.aniso

Anisotropic, magneto-optic, liquid-crystal and chiral layers with 4x4 matrices.

- `aniso_rt(eps_layers, d, n_in, exit_medium, wavelengths, angles=None, *, xi=None, sample_azimuth=0.0, layer_kinds=None, method='smatrix', me=None, remat=False)`: Jones matrices `(n_angles, n_wl, 2, 2)` of a stack
- `aniso_rt_incoherent(eps_layers, d, n_in, exit_medium, wavelengths, angles=None, *, xi=None, incoherent_layers, method='mueller_series', n_avg=32, window=None, sample_azimuth=0.0)`: Like `aniso_rt`, but the layers `incoherent_layers` (counted from 0) are thicker than the coherence length
- `aniso_rt_point(eps_layers, d, n_in, exit_medium, wavelength, xi, *, layer_kinds=None, method='smatrix', me=None, remat=False)`: One wavelength and one in-plane wavevector `xi = n sin(theta)`
- `AnisotropicHalfSpace(eps, eps_o=None, eps_e=None)`: `eps (3, 3)` in the laboratory frame
- `Biaxial(*, nx, ny, nz, euler=None, meta=('biaxial', '', '', '', 0.0, inf, None, False, (), ()))`: Three principal indices
- `biaxial_eps(n_a, n_b, n_c, *, euler=(0.0, 0.0, 0.0))`: Three principal indices and z-x-z Euler angles `(..., 3)`
- `check_berreman_stack(eps_layers, d, wavelengths, n_in=1.0)`: Warnings for `aniso_rt` (host side)
- `check_bianisotropic(eps, mu, xi_me, zeta_me)`: Remarks on one material (host side)
- `check_principal_stack(nk_xyz, *, rtol=1e-06)`: Reasons why `rt_diagonal` does not apply (host side)
- `check_smatrix_stack(eps_layers, d, wavelengths)`: Warnings for `aniso_rt` with `method="smatrix"` (host side)
- `cholesteric_band(n_o, n_e, pitch)`: Edges `(n_o p, n_e p)` of the reflection band at normal incidence
- `cholesteric_slices(n_o, n_e, *, pitch, thickness, n_slices, handedness='right', tilt=0.0, phase0=0.0)`: Helix with a full turn per `pitch`
- `circular_asymmetry(powers)`: `(P_R - P_L) / (P_R + P_L)` where `P_R` is the whole power that comes from right-handed input
- `circular_basis_matrix(*, handedness='optics')`: Columns: right-handed and left-handed light in the basis (s, p)
- `circular_indices(n0, kappa)`: Indices `(n0 + kappa, n0 - kappa)` of the two circular waves
- `circular_rt(J, *, handedness='optics')`: Powers `[out, in]` in (R, L)
- `delta_matrix(eps, xi, *, mu=None, xi_me=None, zeta_me=None)`: `Delta (..., 4, 4)` from `eps (..., 3, 3)`
- `delta_matrix_bianisotropic(eps, mu, xi_me, zeta_me, xi)`: The same matrix for `D = eps E + xi_me H` and `B = zeta_me E + mu H` (relative tensors, each `(..., 3, 3)`)
- `diagonal_eps(n_x, n_y, n_z)`: Principal axes along the laboratory axes; arguments are indices, not permittivities
- `director_slices(n_o, n_e, twist, tilt, thickness)`: Slices of equal thickness: `eps (..., N, 3, 3)` and `d (N,)`
- `director_to_eps(n_o, n_e, twist, tilt=0.0)`: Permittivity tensor of a liquid crystal with this director
- `director_vector(twist, tilt)`: `(cos tilt cos twist, cos tilt sin twist, sin tilt)`
- `faraday_angles(t, *, incident='s', exact=True)`: The same for the transmitted light (`JonesRT.t`, isotropic exit medium)
- `from_rii_uniaxial(shelf, book, page_o, page_e, *, optic_axis='z', theta=0.0, phi=0.0, **load)`: Ordinary and extraordinary page of refractiveindex.info, for example `("main", "Al2O3", "Malitson-o", "Malitson-e")` (reads files)
- `generalized_ellipsometry(r, *, delta_range='0_2pi')`: Generalized ellipsometric angles (M
- `GEResult(psi_pp, delta_pp, psi_ps, delta_ps, psi_sp, delta_sp)`: Angles in radians of `r_pp / r_ss`, `r_ps / r_pp` and `r_sp / r_ss` (first letter: outgoing wave)
- `halfspace_modes(medium, xi)`: Waves of an `IsotropicHalfSpace`, an `AnisotropicHalfSpace` or of a number (the index); ready-made `HalfSpaceModes` pass through
- `HalfSpaceModes(W, q, Sz, flags)`: The four plane waves of a medium: (forward 1, forward 2, backward 1, backward 2)
- `is_diagonal(material)`: `True` if the type and the static fields say that the tensor is diagonal in the laboratory frame
- `isotropic_eps(n)`: `n^2` times the unit matrix
- `isotropic_jones(r_s, r_p)`: Jones matrix `diag(r_s, r_p)`
- `IsotropicHalfSpace(n)`: A half-space with the complex index `n`
- `JonesRT(r, t, R, T, T_total)`: Matrices `(..., 2, 2)` in the basis (s, p) with the indices `[out, in]`
- `kerr_angles(r, *, incident='s', exact=True)`: Kerr rotation and ellipticity from `JonesRT.r`
- `KerrResult(rotation, ellipticity)`: Rotation and ellipticity in radians
- `magnetization_vector(theta, phi)`: Unit vector `(..., 3)`: polar geometry `theta = 0`, longitudinal `(pi/2, 0)`, transverse `(pi/2, pi/2)`
- `magneto_optic_eps(eps_d, Q, m)`: Tensor of a magnetized medium (see the module) from `eps_d`, the Voigt constant `Q` and the unit vector `m (..., 3)`
- `MagnetoElectric(mu=None, xi_me=None, zeta_me=None)`: Relative tensors `(..., N, 3, 3)` of all layers; `None` stands for `mu = 1` or no coupling
- `mueller_from_jones(J, *, basis='sp', s34_sign=-1)`: Mueller matrix `(..., 4, 4)`; the Stokes vector counts p light as positive Q, as in `jones_to_mueller`
- `mueller_rt(rt, *, mode='reflection', normalized=False, s34_sign=-1)`: Mueller matrix of the reflected or transmitted light
- `MuellerRT(M_R, M_T)`: Matrices `(n_angles, n_wl, 4, 4)`, not normalized: `M[0, 0]` is the power for unpolarized light
- `nk_principal(material, wavelength_m)`: Complex indices `(..., 3)` along the principal axes of the crystal; for `optic_axis` x, y or z in the order of the laboratory axes
- `nk_tensor(material, wavelength_m)`: Relative permittivity `(..., 3, 3)` in the laboratory frame
- `offdiagonal_block_norm(M)`: Size of the two 2x2 blocks that couple (I, Q) to (U, V); 0 for every isotropic sample
- `pasteur_tensors(kappa)`: `(i kappa I, -i kappa I)` for the chirality `kappa (...)`
- `plan_cholesteric(thickness, pitch, slices_per_pitch=32)`: Number of slices for a given number of slices per pitch (host side)
- `propagator(eps, xi, d, k0, *, kind='general', mu=None, xi_me=None, zeta_me=None)`: `expm(i k0 d Delta) (4, 4)` for one layer: `Psi(z + d) = P Psi(z)`
- `resolve_principal(materials, layout, wavelengths)`: `(n_wl, N+2, 3)` for `rt_diagonal`
- `resolve_tensors(materials, layout, wavelengths)`: `(n_wl, N+2, 3, 3)`; isotropic materials give `n^2 I`
- `rotate_eps(eps, R)`: `R eps R^T`
- `rotation_matrix(alpha, beta, gamma)`: `Rz(alpha) Rx(beta) Rz(gamma)`: the columns are the crystal axes in the laboratory frame
- `rt_diagonal(nk_xyz, thickness, wavelengths, angles=None, *, xi=None, polarization='s', azimuth_quarter_turns=0)`: Reflection and transmission of a stack with indices `nk_xyz (n_wl, N+2, 3)`; results `(n_angles, n_wl)`
- `star_product(top, below)`: Two structures on top of each other (R
- `swap_basis(J)`: (s, p) to (p, s) and back
- `thickness_window(n_mean, wavelength, theta=0.0, *, n_periods=1)`: Width of the window that holds `n_periods` fringes of a layer of index `n_mean` (light from air at `theta`)
- `to_circular_basis(J, *, handedness='optics')`: `U^-1 J U` with the indices (R, L)
- `transverse_kerr(R_plus, R_minus)`: `2 (R+ - R-) / (R+ + R-)` of p light for `m = +y` and `-y`
- `twisted_nematic_slices(n_o, n_e, *, thickness, total_twist, pretilt=0.0, n_slices, phase0=0.0)`: Cell without voltage: linear twist, constant tilt
- `Uniaxial(*, no, ne, optic_axis='z', theta=0.0, phi=0.0, meta=('uniaxial', '', '', '', 0.0, inf, None, False, (), ()))`: Ordinary and extraordinary index
- `uniaxial_eps(n_o, n_e, *, theta=0.0, phi=0.0)`: `n_o^2 I + (n_e^2 - n_o^2) a a^T` with the optic axis `a` in the direction `(theta, phi)`
- `uniaxial_halfspace(n_o, n_e, *, theta=0.0, phi=0.0, xi=0.0)`: Waves of a uniaxial crystal from its two indices and the direction of its axis
- `validate_aniso(material, wavelength_m=None)`: Raise `ValueError` for a wrong axis, a wrong shape, or components that do not cover `wavelength_m` (host side)

## tmmax.experimental.color

Colour descriptors, rendering index and appearance models.

- `CAM16_to_UCS(spec)`: Uniform coordinates `J', a', b'`
- `CAM16Spec(J, C, h, Q, M, s)`: Lightness, chroma, hue (degrees), brightness, colourfulness, saturation
- `cct_duv(uv, locus)`: Correlated colour temperature in kelvin and signed distance from the black-body curve (positive above it)
- `colour_rendering_index(T, tables, *, reference='illuminant')`: Colour rendering of the light `T (..., n) * illuminant`
- `delta_E_CAM16UCS(XYZ1, XYZ2, white_XYZ, *, L_A=64.0, Y_b=20.0, surround='average')`: Distance in CAM16-UCS
- `Dominant(wavelength, purity_excitation, purity_colorimetric, complementary, valid)`: `complementary` is True for purples: `wavelength` is then on the opposite side of the white point
- `dominant_wavelength(xy, white_xy, locus)`: Dominant wavelength and purity of chromaticities `(..., 2)`
- `Locus(wavelength, xy)`: Chromaticity of pure light
- `metamerism_index(R_a, R_b, wavelengths, *, ref='D65', test='A', observer='CIE1931_2', metric='dE2000', extrapolation='hold')`: Colour difference of two spectra under a reference and under a test light (host side builds the weights)
- `observer_metamerism(spectra_a, spectra_b, wavelengths, *, observers=('CIE1931_2', 'CIE2015_2'), illuminant='D65', extrapolation='hold')`: CIEDE2000 between two spectra for every observer, on a first axis (host side builds the weights)
- `planckian_locus(*, t_min=1000.0, t_max=25000.0, n=2000, observer='CIE1931_2', c2=0.014388)`: Black-body chromaticities on a logarithmic temperature scale (host side)
- `PlanckLocus(temperature, uv)`: CIE 1960 `u, v` of black bodies
- `rendering_setup(wavelengths, *, illuminant='D65', observer='CIE1931_2')`: Tables for a grid that covers 380 to 780 nm (host side); 5 nm steps are the standard
- `RenderingResult(Ra, Ri, Ei, cct)`: `Ra` is the mean of the first eight `Ri`
- `RenderingTables(wavelengths, light, cmf, samples, locus, daylight)`: Everything on one wavelength grid
- `spectral_locus(observer='CIE1931_2', *, band=(3.8e-07, 7e-07))`: The horseshoe of the chromaticity diagram (host side)
- `whiteness_cie(XYZ, white_XYZ, *, observer='CIE1931_2')`: CIE whiteness `W` and tint `T` for D65. Meaningful for `40 < W < 5 Y - 280` and `-4 < T < 2`
- `xy_to_uv60(xy)`: CIE 1960 `u, v`
- `XYZ_to_CAM16(XYZ, white_XYZ, *, L_A=64.0, Y_b=20.0, surround='average')`: CIECAM16 appearance of XYZ (0 to 100)
- `yellowness_astm_e313(XYZ, *, coeffs=(1.2985, 1.1335))`: ASTM E313 yellowness `100 (Cx X - Cz Z) / Y`

## tmmax.experimental.emission

Dipole emission in multilayers and light extraction from OLEDs.

- `channel_fractions(channels)`: Every channel over the sum of all
- `Channels(air, substrate, waveguide, evanescent, absorbed)`: Emitted power per channel, relative to the emission in an infinite medium
- `dissipation_spectrum(stack, wavelength, u, *, emitter_layer, z)`: Spectrum at `u (n_u,)` for a dipole in the layer `emitter_layer` at the height `z` (metres) above its lower interface
- `DissipationSpectrum(u, perp, par_s, par_p)`: Power per `du / |l|`: multiply with `EmissionQuadrature.weight` and add up, or divide by `|l|` for the power per `du`
- `emission_channels(stack, wavelength, *, emitter_layer, z, orientation=0.6666666666666666, n_outside=1.0, incoherent_substrate=True, quadrature=None)`: Split of the emitted power at one wavelength (host side, the result can be mapped by a loop over wavelengths)
- `emission_quadrature(*, u_max=60.0, breaks=(), n_per_panel=24, n_panels=160, detour_from=None)`: Composite Gauss-Legendre rule (host side)
- `EmissionQuadrature(u, weight, prop, segment, place)`: Nodes `u` with weights of `du / l` (`l` replaced by `|l|`); `segment` numbers the intervals between the `breaks`
- `far_field_pattern(stack, wavelength, angles, *, emitter_layer, z, orientation=0.6666666666666666, n_outside=1.0, incoherent_substrate=True)`: `(I_s, I_p)` per steradian at the `angles` (radians, outside the glass)
- `outcoupling_efficiency(stack, wavelengths, photon_spectrum, *, emitter_layer, z, orientation=0.6666666666666666, quantum_yield=1.0, channel='air', **kw)`: Share of the excitons that send a photon into `channel`, averaged over the emission spectrum (photon numbers)
- `Purcell(perp, par, iso)`: Emitted power over the power in an infinite medium: dipole perpendicular and parallel to the layers, and the isotropic average
- `purcell_factors(stack, wavelength, *, emitter_layer, z, quadrature=None)`: Purcell factors

## tmmax.experimental.glazing

Windows: transmittance, solar factor and colours in the style of EN 410 and ISO 9050.

- `check_glazing_range(stack, setup)`: Messages about materials without data in 300 to 2500 nm (host side)
- `glazing_report(stack, setup, *, pane_layers, angles=(0.0,), emissivity_inside=0.837, h_gap=None, polarization='u')`: Light and solar numbers of a glazing
- `glazing_setup(wavelengths=None, *, illuminant='D65', observer='CIE1931_2', step=5e-09, **constants)`: Weights on 300 to 2500 nm (host side); `constants` replace the heat-transfer fields
- `GlazingReport(angles, tau_v, rho_v_front, rho_v_back, tau_uv, tau_e, rho_e_front, rho_e_back, alpha_e, alpha_pane, g_value, Lab_T, Lab_front, Lab_back)`: Arrays `(n_angles,)` unless noted
- `GlazingSetup(wavelengths, color, w_visible, w_solar, w_uv, h_outside=23.0, h_inside_convection=3.6, h_inside_radiation=4.4, eps_ref=0.837)`: Grid, weights and heat-transfer constants in W m^-2 K^-1 (as quoted for EN 410:2011; not checked against the standard)
- `inward_fractions(setup, h_inside, h_gap, n_panes)`: Share of the heat absorbed in each pane that flows indoors, `(n_panes,)`, from thermal resistances in series

## tmmax.experimental.manufacturing

Experimental manufacturing tools.

- `BroadbandPlan(wavelengths, weights=None, angle=0.0, quantity='T', polarization='s', criterion='discrepancy', window=0.3, n_steps=200, gn_steps=3)`: `criterion="discrepancy"` stops where the measured spectrum is closest to the design spectrum of the finished layer; `"estimate"` stops when the fitted thickness reaches the design thickness
- `simulate_broadband_run(stack, plan, conditions, key)`: One run; `signal` of the result is the mean of the spectrum at the stop
- `simulate_broadband_runs(stack, plan, conditions, key, *, n_runs, chunk_size=32)`: Many runs, with a leading axis `n_runs`
- `thickness_estimate(measured, model, d0, weights, steps=3)`: Least-squares thickness of one layer from a measured spectrum: `steps` Gauss-Newton steps on `model(d) (n_wl,)` from `d0`

## tmmax.experimental.materials_choice

Which material should each layer be? Genetic search, a differentiable relaxation, and flip-flop.

- `allowed_mask(n_layers, n_candidates, forbidden=None)`: `(n_layers, M)` bool
- `candidate_stack(incident, candidates, exit, *, n_layers, thickness)`: A stack with `n_layers` layers that cycle through the candidates (host side)
- `discretize(design, stack, candidates, *, merge=True)`: Take the best material of every layer (host side) and join equal neighbours
- `flip_flop(stack, targets, *, pair, max_flips=100, chunk_size=64, merge=True)`: Improve a design on a fine grid of thin sublayers: every step tries to switch each sublayer between the two materials `pair` and keeps the best
- `genetic_materials(key, stack, targets, *, candidates, bounds=(5e-09, 2.5e-07), allowed=None, pop_size=96, generations=150, polish_every=10, polish_steps=8, n_elite=4, p_mut=1.0, p_cross=0.8)`: Genetic search over the material and the thickness of every layer; every `polish_every` generations the best designs are refined by gradients
- `MaterialSearch(stack, value, history)`: Best stack, its value, and the best value of every generation
- `relaxed_stack(design, stack, candidates, *, temperature=1.0, key=None, hard=False)`: Stack whose layers are weighted means of the candidates, `softmax(logits / temperature)`
- `RelaxedDesign(logits, thickness)`: Logits `(n_layers, n_materials)` and thicknesses of a design with blended materials
- `SoftIndex(materials, weights)`: Weighted mean of the permittivities of several materials: a stand-in during optimization, not a physical mixture
- `train_relaxed(stack, targets, *, candidates, key=None, steps=400, learning_rate=0.05, tau=(1.0, 0.05), scale=1e-07, bounds=(0.0, 4e-07))`: Adam on the logits and thicknesses while the temperature falls from `tau[0]` to `tau[1]`

## tmmax.experimental.modes

Guided and leaky modes, photonic crystals and surface states.

- `atr_absorbance(R, *, floor=1e-12)`: `-log10(R)`
- `atr_penetration_depth(wavelength, n_crystal, n_sample, theta)`: Depth in metres where the evanescent field has fallen to `1/e`; NaN below the critical angle
- `bloch_admittance(cell, wavelengths, xi, *, polarization='s')`: `H / E` of the Bloch wave that decays (or travels) away from the start of the period
- `bloch_phase(cell, wavelengths, xi, *, polarization='s')`: `K L` with the real part between 0 and pi and the decay per period as the imaginary part (>= 0)
- `bsw_scan(stack, wavelength, layer, thicknesses, *, xi_min, xi_max, polarization='s', sheet=(1, 1), max_modes=4)`: Modes for several thicknesses of one layer, for example the last layer of a mirror; fields `(n_thicknesses, max_modes)`
- `confinement_factor(stack, wavelength, neff, *, layer, polarization='s', sheet=(1, 1), measure='intensity')`: Share of the mode in `layer` (0 is the first layer, -1 the medium above, `N` the medium below the stack)
- `count_modes(stack, wavelength, *, box, polarization='s', sheet=(1, 1), n_points=4096)`: Number of modes inside `box = (re_min, re_max, im_min, im_max)` from the winding of the phase along its border
- `dispersion_map(stack, wavelengths, xi, *, polarization='p', quantity='log_abs_inv_r')`: `(n_xi, n_wl)` map whose dark lines (`"log_abs_inv_r"`) or bright lines (`"im_r"`, `"absorptance"`) are modes
- `find_modes(stack, wavelength, *, xi_min, xi_max, polarization='s', sheet=(1, 1), n_seeds=128, max_modes=16, n_newton=40, seed_imag=0.0001, imag_max=0.5)`: All modes with `xi_min < Re xi < xi_max` that Newton's method reaches from `n_seeds` points on this line
- `follow_modes(stack, wavelengths, xi0, *, polarization='s', sheet=(1, 1), n_newton=12)`: Follow modes from the first wavelength: `(neff, alive)` of shape `(n_modes, n_wl)`
- `group_index(stack, wavelength, neff, *, polarization='s', sheet=(1, 1))`: `n_g = n - wl dn/dwl` of the mode next to `neff`, with the dispersion of the materials
- `half_trace(cell, wavelengths, xi, *, polarization='s')`: `(M11 + M22) / 2`, `(n_xi, n_wl)` complex; real for lossless cells
- `in_gap(cell, wavelengths, xi, *, polarization='s')`: `(n_xi, n_wl)` bool: no wave travels through the infinite crystal (lossless cells)
- `layer_integrals(stack, wavelength, neff, *, polarization='s', sheet=(1, 1), measure='intensity', n_quad=64)`: Integral of `|E|^2` (`"intensity"`) or of the flux along the guide (`"power"`) over every medium, `(N+2,)`, both half-spaces included
- `mode_function(xi, stack, wavelength, *, polarization='s', sheet=(1, 1))`: The function whose zeros are the modes, at one complex `xi`
- `mode_profile(stack, wavelength, neff, z, *, polarization='s', sheet=(1, 1))`: Field of a mode at the depths `z` (metres, 0 at the first interface, any sign); the largest `|E|^2` is 1
- `ModeSet(neff, valid)`: `neff (max_modes,)` sorted by falling real part; unused places hold NaN and `valid` is `False`
- `omnidirectional_band(cell, wavelengths, n_incident, *, n_xi=91)`: `(n_wl,)` bool: s and p light from a medium of index `n_incident` is in a gap at every angle (J
- `propagation_length(neff, wavelength)`: Distance in metres over which the power falls to `1/e`; infinite for a lossless mode
- `quarter_wave_stopband(n_high, n_low, wavelength0, *, order=1)`: Short and long edge of the gap of odd `order` at normal incidence
- `refine_mode(xi0, stack, wavelength, *, polarization='s', sheet=(1, 1), n_newton=30)`: The mode next to `xi0`
- `slab_modes(n_substrate, n_core, n_cover, thickness, wavelength, *, polarization='s')`: Effective indices of all bound modes, highest first; lossless media, `n_core` the largest index
- `tamm_condition(stack, wavelength, *, layer, xi=0.0, polarization='s')`: `1 - r_up r_down exp(2 i k0 q d)` inside `layer`: small where a state is bound there, for example between a metal and a mirror
- `tamm_phase(stack, wavelength, *, layer, xi=0.0, polarization='s')`: Phase of the round trip in `layer`, between -pi and pi

## tmmax.experimental.pulse

Pulses that go through dispersive optics, and prism and grating pairs.

- `apply_amplitude(pulse, amplitude)`: Multiply with a complex transfer function on the same grid
- `apply_dispersion(pulse, disp, *, angle_index=0)`: Send the pulse through an element: a `Dispersion` or `PhaseDerivatives` of `tmmax.ultrafast` on the grid `pulse.omega`
- `check_window(pulse, disp)`: Say when the group delays of an element do not fit into the time window, so that the pulse wraps around (host side)
- `fourier_limit(pulse)`: The shortest pulse with the same power spectrum
- `fwhm(t, intensity)`: Full width at half maximum, between the outermost crossings (for reports, not for gradients)
- `gaussian_pulse(omega, *, center_wavelength, fwhm_fs)`: Fourier-limited Gaussian; `fwhm_fs` is the width of the intensity
- `grating_pair(omega, *, groove_density, separation, angle, diffraction_order=-1, order=3)`: One pass through two parallel gratings (E
- `omega_grid(center_wavelength, *, n_points=4096, time_window=2000.0)`: Frequencies around the carrier for a time window in fs
- `peak_ratio(pulse)`: Peak power over that of the Fourier-limited pulse with the same spectrum
- `prism_pair(omega, index, *, apex_separation, insertion=0.0, reference_wavelength, apex_angle=None, order=3)`: One pass through two prisms, tip to tip (R
- `Pulse(omega, field, omega0)`: Complex spectral field `E(omega)` on a uniform grid in rad/fs
- `pulse_from_spectrum(wavelengths, intensity, omega, *, center_wavelength=None)`: Pulse with a flat phase from a measured spectrum per wavelength; the density per frequency is `S wl^2 / (2 pi c)`
- `rms_width(t, intensity)`: Standard deviation of the intensity in time: smooth, so use it as a merit
- `satellite_fraction(pulse, *, window_fwhm=2.0)`: Share of the energy further than `window_fwhm` Fourier-limited widths from the peak
- `sech2_pulse(omega, *, center_wavelength, fwhm_fs)`: Fourier-limited sech^2 pulse
- `time_domain(pulse, *, centre=True)`: `(t, E(t))` with `t` in fs and the carrier removed; `centre` takes out the mean group delay

## tmmax.experimental.thermal

Near-field radiative heat transfer.

- `heat_transfer_coefficient(body1, body2, gap, T, omegas, *, n_prop=64, n_evan=256, decay_cut=20.0)`: `dq/dT` in W/(m^2 K) for bodies near the same temperature
- `HeatFlux(q, spectral, propagating, evanescent)`: Total flux, its spectrum, and the shares of travelling and evanescent waves
- `nearfield_heat_flux(body1, body2, gap, T1, T2, omegas, *, n_prop=64, n_evan=256, decay_cut=20.0)`: Heat flux between the bodies at `T1` and `T2` (kelvin) across `gap` (metres)
- `polar_dielectric(eps_inf, w_to, w_lo, gamma)`: One phonon oscillator from frequencies in rad/s: `eps = eps_inf (w_lo^2 - w^2 - i g w) / (w_to^2 - w^2 - i g w)`
- `transmission_function(r1, r2, decay_or_phase, prop)`: Transmission probability from the reflection amplitudes of the two bodies; `decay_or_phase = kz gap` (real for travelling waves)

## tmmax.experimental.xrr

Specular X-ray and neutron reflectivity.

- `angle_from_q(q, wavelength)`: Grazing angle (radians) of the momentum transfer `q`
- `apply_footprint(R, alpha, **kw)`: Reflectivity as measured with a beam that is wider than the sample
- `check_xrr_stack(q, sld, thickness, roughness=None)`: Likely mistakes in words (host side)
- `correct_footprint(R, alpha, **kw)`: Undo the footprint in measured data; noise at small angles grows as well
- `critical_q(delta_sld)`: Edge of total reflection for a step `delta_sld` of the real SLD
- `delta_beta_from_sld(sld, wavelength)`: `(delta, beta)` of the X-ray index `1 - delta + i beta`
- `fit_xrr(model, data, free, *, floor=1e-12, **options)`: Least-squares fit of the logarithm of the curve (host side)
- `footprint_factor(alpha, *, sample_length, beam_width, profile='uniform')`: Share of the beam that hits the sample at the grazing angle `alpha`; `beam_width` is the full width (`"uniform"`) or the FWHM (`"gauss"`)
- `neutron_sld(n_atoms, b_coherent, b_absorption=0.0)`: SLD in 1/angstrom^2 from scattering lengths in fm
- `number_density(mass_density, molar_mass, counts=1.0)`: Atoms per angstrom^3 from g/cm^3, g/mol and the number of atoms per formula unit
- `q_from_angle(alpha, wavelength)`: Momentum transfer of the grazing angle `alpha` (radians, from the surface)
- `read_reflectivity(path, *, q_unit='1/A', delimiter=None)`: Read 2 to 4 columns `q, R, dR, dq`
- `reflectivity(q, sld, thickness, roughness=None, *, model='nevot_croce')`: `|r|^2`; see `reflectivity_amplitude`
- `reflectivity_amplitude(q, sld, thickness, roughness=None, *, model='nevot_croce')`: Complex amplitude `(n_q,)` for a beam from above
- `simulate(m, q, dq=None)`: Measured curve: footprint inside the smearing, then scale and background
- `sld_from_delta_beta(delta, beta, wavelength)`: SLD of the X-ray index `n = 1 - delta + i beta`
- `sld_from_formula(formula, density, *, wavelength=None)`: SLD in 1/angstrom^2 from tables of the package `periodictable`: X-rays if a `wavelength` in angstrom is given, else neutrons
- `smear_gaussian(fn, params, q, dq, *, n_points=17, width='fwhm', relative=False, q_floor=1e-06)`: Curve `fn(params, q)` with a Gaussian resolution, by Gauss-Hermite quadrature
- `xray_sld(n_atoms, f1, f2)`: SLD in 1/angstrom^2 from atoms per angstrom^3 and the scattering factors `f1, f2` of every element
- `XrrData(q, y, sigma, dq=None)`: Measured curve: `q` in 1/angstrom, reflectivity, its standard deviation and the resolution (or `None`)
- `XrrModel(sld_re, sld_im, thickness, roughness, scale=1.0, background=0.0, sample_length=None, beam_width=None, wavelength=None, profile='uniform', width='fwhm', relative=False, n_points=17)`: Sample and instrument

## tmmax.tmm

- `find_coh_and_incoh_indices(coherency_list)`: This function determines the coherent and incoherent layers in an optical multilayer thin-film stack
- `tmm(material_list, thickness_list, wavelength_arr, angle_of_incidences, coherency_list=None, polarization='s', *, incoherent=None, out_of_range=None, method='transfer')`: Perform the Transfer Matrix Method (TMM) for multilayer thin films
- `tmm_coh(material_list, thickness_list, wavelength_arr, angle_of_incidences, polarization)`: Perform the Transfer Matrix Method (TMM) for coherent multilayer thin films
- `tmm_coh_single_wl_angle_point(data, material_distribution, thickness_list, wavelength, angle_of_incidence, polarization)`: This function implements the JIT-ed version of Transfer Matrix Method (TMM) to compute the reflectance (R) and transmittance (T) of a coherent multilayer thin-film structure for a given wavelength, angle of incidence, and polarization
- `tmm_coh_single_wl_angle_point_jit(data, material_distribution, thickness_list, wavelength, angle_of_incidence, polarization)`: This function implements the JIT-ed version of Transfer Matrix Method (TMM) to compute the reflectance (R) and transmittance (T) of a coherent multilayer thin-film structure for a given wavelength, angle of incidence, and polarization
- `tmm_incoh_single_wl_angle_point(data, material_distribution, thickness_list, coherent_layer_indices_forward, incoherent_layer_indices_forward, coherency_indices_forward, coherent_layer_indices_backward, coherency_indices_backward, wavelength, angle_of_incidence, polarization)`: This function implements the Transfer Matrix Method (TMM) to compute the reflectance (R) and transmittance (T) of a incoherent multilayer thin-film structure for a given wavelength, angle of incidence, and polarization
- `vectorized_coh_tmm(data, material_distribution, thickness_list, wavelengths, angle_of_incidences, polarization)`: This function is designed to vectorize the Transfer Matrix Method (TMM) calculations over two axes: wavelength and angle of incidence
- `vectorized_incoh_tmm(data, material_distribution, thickness_list, coherent_layer_indices_forward, incoherent_layer_indices_forward, coherency_indices_forward, coherent_layer_indices_backward, coherency_indices_backward, wavelengths, angle_of_incidences, polarization)`: This function is designed to vectorize the Transfer Matrix Method (TMM) calculations over two axes: wavelength and angle of incidence

## tmmax.data

- `add_material_to_nk_database(wavelength_arr, refractive_index_arr, extinction_coeff_arr, material_name='', *, database=None)`: Add material properties to the nk database by saving the data into a CSV file
- `calculate_chromatic_dispersion(material_name)`: Calculate the chromatic dispersion, which is the derivative of the refractive index with respect to wavelength
- `clear_table_cache()`: Empty the host-side material table cache used by `create_data`
- `common_wavelength_band(material_list)`: Compute the common wavelength band across a list of materials based on their n-k data
- `create_data(material_set)`: This function loads material data for a given list of materials and prepares a 3D JAX array containing the material properties
- `create_nk_list(material_distribution, data, wavelength)`: This function generates a list of complex refractive indices (nk) for a multilayer thin film structure based on the provided material distribution, wavelength, and material data
- `get_max_absorption_wavelength(material_name)`: Calculate the wavelength at which the absorption coefficient is maximized
- `interpolate_1d(x, y)`: Creates a 1D linear interpolation function based on the provided x and y arrays
- `interpolate_nk(material_name, *, out_of_range='linear')`: Load the nk data for a given material and return a callable function that computes the complex refractive index for any wavelength
- `load_nk_data_csv(material_name='')`: Load the refractive index (n) and extinction coefficient (k) data for a given material: (n + 1j * k)
- `load_nk_data_numpy(material_name='')`: Load the refractive index (n) and extinction coefficient (k) data for a given material: (n + 1j * k)
- `material_distribution_to_set(material_distribution)`: This function takes a list of material names representing a multilayer thin film and converts it into two outputs: a unique set of materials and a corresponding list of integers that represent the materials by their enumerated indices
- `prepare_material_data(data_container, num_of_materials, max_dim)`: This function processes a list of material data and standardizes their dimensions by padding or repeating data to match the maximum data length (`max_dim`) among all materials
- `repeat_last_element(array, repeat)`: The function appends (or pads) the last element of the input `array` to the end of the array `repeat` number of times
- `visualize_material_properties(material_name='', logX=False, logY=False, eV=False, savefig=False, save_path=None)`

## tmmax.analysis

- `generate_random_deviated_thicknesses(key, thicknesses, thickness_deviation_list, sensitivity_analysis_sample_num)`: Generate deposition thickness samples with random deviations from the target thicknesses
- `thickness_sensitivity(material_list, thickness_list, thickness_deviation_list, wavelength_arr, angle_of_incidences, coherency_list=None, polarization='s', sensitivity_analysis_sample_num=20, seed=1903, *, incoherent=None)`: Quantifies the sensitivity of the optical response of a multilayer thin-film stack to random deviations in layer thicknesses using the Transfer Matrix Method (TMM)
