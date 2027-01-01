Specialist tools
================

Everything on this page lives in ``tmmax.experimental``. It is tested like the rest of the library, but names and arguments may still change. All functions
are pure and work under ``jit``, ``vmap`` and ``grad`` unless the text says otherwise. Use double precision here.

.. code-block:: python

    import jax
    import numpy as np
    import tmmax

    jax.config.update("jax_enable_x64", True)

Guided modes and periodic stacks
--------------------------------

A mode is a field that needs no incoming light. ``find_modes`` returns the effective indices between two limits; loss shows up as a positive imaginary part.

.. code-block:: python

    from tmmax.experimental import modes

    guide = tmmax.make_stack([1.0, 2.0, 1.45], [600e-9])
    found = modes.find_modes(guide, 1.55e-6, xi_min=1.451, xi_max=1.999)
    neff = found.neff[found.valid]
    print(neff, modes.slab_modes(1.45, 2.0, 1.0, 600e-9, 1.55e-6))   # the exact answer for one layer
    print(modes.count_modes(guide, 1.55e-6, box=(1.451, 1.999, -0.01, 0.01)))
    print(modes.group_index(guide, 1.55e-6, neff[0]), modes.confinement_factor(guide, 1.55e-6, neff[0], layer=0))

``sheet=(1, -1)`` looks for leaky modes, whose wave in the last medium travels away. ``mode_profile`` gives the fields, ``follow_modes`` traces modes over a
range of wavelengths and ``dispersion_map`` computes the usual picture without solving for them; ``tmmax.plot.plot_dispersion_map`` draws it.

A stack can also be the unit cell of a crystal. The outer media are ignored.

.. code-block:: python

    cell = tmmax.make_stack([1.0, 2.3, 1.45, 1.0], [550e-9 / 4 / 2.3, 550e-9 / 4 / 1.45])
    wl = np.linspace(400e-9, 800e-9, 5)
    print(modes.in_gap(cell, wl, 0.0), modes.quarter_wave_stopband(2.3, 1.45, 550e-9))

``tamm_phase`` and ``bsw_scan`` find Tamm plasmons and Bloch surface waves; ``atr_penetration_depth`` belongs to attenuated total reflection.

Lasing threshold
----------------

``lasing_threshold`` looks for the gain and the wavelength at which light leaves the stack although none comes in.

.. code-block:: python

    from tmmax.experimental import active

    slab = tmmax.make_stack([1.0, 3.5, 1.0], [1e-6])
    out = active.lasing_threshold(slab, [1.0], wavelength_guess=1e-6)
    print(out.wavelength, out.gain)   # gain in 1/m

Above the threshold reflection and transmission of a linear calculation have no meaning. Check a stack with gain with this function first.

Dipoles and OLEDs
-----------------

``emitter_layer`` counts layers from 0; ``z`` is the height above the lower interface of that layer, which must be lossless.

.. code-block:: python

    from tmmax.experimental import emission

    oled = tmmax.make_stack([0.65 + 5.3j, 1.75, 1.72, 1.8 + 0.01j, 1.52], [60e-9, 50e-9, 120e-9])   # Al | ETL | HTL | ITO | glass
    print(emission.purcell_factors(oled, 520e-9, emitter_layer=1, z=20e-9))
    channels = emission.emission_channels(oled, 520e-9, emitter_layer=1, z=20e-9)
    print(emission.channel_fractions(channels))

``outcoupling_efficiency`` averages over an emission spectrum and includes the quantum yield of the emitter.

X-ray and neutron reflectivity
------------------------------

Here lengths are in angstrom and the media are given by their scattering length density in 1/angstrom^2, as in other reflectivity programs.

.. code-block:: python

    from tmmax.experimental import xrr

    q = np.linspace(0.01, 0.4, 200)
    sld = np.array([0, 1.23e-4 + 1.3e-5j, 2.0e-5 + 4.6e-7j])          # air | gold | silicon at 1.54 angstrom
    R = xrr.reflectivity(q, sld, [200.0], roughness=[4.0, 3.0])
    model = xrr.XrrModel(sld.real, sld.imag, np.array([200.0]), np.array([4.0, 3.0]))
    print(xrr.simulate(model, q[:3], 0.002))                          # with the resolution of the instrument

``xrr.fit_xrr`` fits such a model to data read with ``xrr.read_reflectivity``.

Pulses
------

``tmmax.ultrafast`` gives the phase of a coating. ``pulse`` applies it to a pulse, together with grating and prism pairs. The convention is
:math:`e^{-i\omega t}`, so a positive group delay moves the pulse to later times.

.. code-block:: python

    from tmmax.experimental import pulse

    p = pulse.gaussian_pulse(pulse.omega_grid(800e-9), center_wavelength=800e-9, fwhm_fs=20.0)
    pair = pulse.grating_pair(p.omega, groove_density=3e5, separation=1e-3, angle=0.2)
    t, E = pulse.time_domain(pulse.apply_dispersion(p, pair))
    print(pulse.fwhm(t, abs(E) ** 2))

Heat transfer across a gap
--------------------------

.. code-block:: python

    from tmmax.experimental import thermal

    sic = tmmax.make_stack([1.0, thermal.polar_dielectric(6.7, 1.494e14, 1.827e14, 8.966e11)], [])
    omega = np.linspace(1e12, 5e14, 2000)
    print(thermal.heat_transfer_coefficient(sic, sic, 100e-9, 300.0, omega))   # W / (m^2 K)

Anisotropic layers
------------------

``tmmax.experimental.aniso`` solves stacks of birefringent, liquid-crystal, magneto-optic and chiral layers with 4x4 matrices. A layer is a permittivity
tensor in the laboratory frame: ``z`` points into the stack and ``x`` lies in the plane of incidence.

.. code-block:: python

    from tmmax.experimental import aniso
    from tmmax.materials import constant

    calcite = aniso.Uniaxial(no=constant(1.658), ne=constant(1.486), optic_axis="tilted", theta=np.pi / 2, phi=np.pi / 4)
    wl = np.linspace(500e-9, 600e-9, 3)
    eps = aniso.resolve_tensors((constant(1.38), calcite), [0, 1], wl)          # (n_wl, n_layers, 3, 3)
    out = aniso.aniso_rt(eps, [100e-9, 1.6e-6], 1.0, 1.0, wl, angles=[0.0, 0.5])
    print(out.T[0, 0])                                                          # [out, in] in the basis (s, p)
    print(aniso.mueller_rt(out, mode="transmission", normalized=True)[0, 0])

* ``method="smatrix"`` (default) is stable for every thickness. ``"transfer"`` is faster, but fails for thick absorbing layers.
* If all axes lie along ``x``, ``y`` or ``z``, ``rt_diagonal`` gives the same numbers with the fast 2x2 solver.
* A birefringent substrate is an ``AnisotropicHalfSpace``; a plate that is thicker than the coherence length goes to ``aniso_rt_incoherent``, which returns
  Mueller matrices.
* ``generalized_ellipsometry``, ``circular_rt`` and ``kerr_angles`` turn Jones matrices into what instruments show.

.. code-block:: python

    eps, d = aniso.cholesteric_slices(1.5, 1.7, pitch=350e-9, thickness=3.5e-6, n_slices=320)
    r = aniso.aniso_rt(eps, d, 1.6, 1.6, [560e-9], [0.0]).r
    print(aniso.circular_rt(r)[0, 0])                                           # right-handed light is reflected

    iron = aniso.magneto_optic_eps(-13.0 + 20.0j, 0.03 + 0.01j, aniso.magnetization_vector(0.0, 0.0))
    print(aniso.kerr_angles(aniso.aniso_rt(iron[None], [1e-7], 1.0, 1.5, [633e-9], [0.0]).r))

    xi_me, zeta_me = aniso.pasteur_tensors(1e-3)
    sugar = aniso.aniso_rt(np.eye(3)[None] * 1.9, [1e-3], 1.38, 1.38, [589e-9], [0.0], me=aniso.MagnetoElectric(xi_me=xi_me[None], zeta_me=zeta_me[None]))
    print(aniso.faraday_angles(sugar.t).rotation)

Choosing materials
------------------

``materials_choice`` changes the materials of the layers as well as their thicknesses: a genetic search, a relaxed design that is trained with gradients and
then rounded, and the flip-flop method.

.. code-block:: python

    from tmmax import design
    from tmmax.experimental import materials_choice as mc
    from tmmax.materials import constant

    start = mc.candidate_stack(1.0, [constant(1.45), constant(2.3)], constant(1.52), n_layers=6, thickness=80e-9)
    wl = np.linspace(500e-9, 600e-9, 9)
    targets = design.compile_targets([design.spectral_target("R", wl, 1.0)])
    ids = sorted(set(start.layout[1:-1].tolist()))
    best = mc.genetic_materials(jax.random.key(0), start, targets, candidates=ids, pop_size=32, generations=20)
    print(best.value, [float(best.stack.materials[i].n) for i in best.stack.layout[1:-1].tolist()])

How far can I trust these modules?
----------------------------------

:doc:`../examples/accuracy_of_specialist_solvers` compares them with closed forms, PyMoosh and refnx. ``python tests/advanced/claims.py`` lists every statement with the test
that settles it. A module moves out of ``tmmax.experimental`` when all of its statements pass and it has been used for at least one release.
