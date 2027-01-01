# Recipes

Every block runs. Each one needs the imports below; `line_filter` and `best` come from earlier blocks. The numbers in the comments come from running them.
Copy a block, then change materials, thicknesses and grids. Design and fitting need `pip install "tmmax[fit,fit-scipy]"`.

Contents: [Design a coating](#design-a-coating) · [Mirrors and filters from formulas](#mirrors-and-filters-from-formulas) · [Your own objective](#your-own-objective) ·
[Fit a measured spectrum](#fit-a-measured-spectrum) · [Ellipsometry](#ellipsometry) · [Fields and absorption per layer](#fields-and-absorption-per-layer) ·
[Solar cell](#solar-cell) · [Colour](#colour) · [Production errors](#production-errors) · [Dispersive mirror](#dispersive-mirror) ·
[Converging beam and slit](#converging-beam-and-slit) · [Surface plasmon sensor](#surface-plasmon-sensor) · [Many stacks at once](#many-stacks-at-once) ·
[Plot and save](#plot-and-save) · [Command line](#command-line)

Start every script like this:

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import tmmax
from tmmax.units import deg, nm, um
```

## Design a coating

Write what you want as targets, start from a known design, refine the thicknesses.

```python
from tmmax import design

start = design.quarter_half_quarter(550 * nm, outer="MgF2", middle="ZrO2", inner="Al2O3", substrate=1.52).stack
targets = design.compile_targets(
    [
        design.spectral_target("R", np.linspace(420, 680, 53) * nm, 0.0, tol=0.005),  # R = 0
        design.spectral_target("R", np.linspace(420, 680, 27) * nm, 0.01, tol=0.01, angle=30 * deg, kind="le"),  # R at most 1 % at 30 deg
    ]
)
best = design.apply_result(start, design.refine(start, targets, bounds=(5 * nm, 300 * nm)))
band = np.linspace(420, 680, 261) * nm
before, after = (float(tmmax.spectrum(s, band).R.mean()) for s in (start, best))
print(best.thickness / nm, before, after)
```

`refine` finds the nearest minimum. Use `design.multistart` to look for others, `design.needle_synthesis` to let the program add layers, and
`design.robust_refine` if the coating has to survive production errors.

## Mirrors and filters from formulas

```python
mirror = design.quarter_wave_mirror(12, 1064 * nm, high="Ta2O5_evap_Franta2015", low="SiO2_Malitson1965", substrate=1.45).stack
print(float(tmmax.spectrum(mirror, [1064 * nm]).R[0, 0]))

line_filter = design.fabry_perot(800 * nm, mirror_pairs=5, high=2.2, low=1.46, substrate=1.52).stack
wl = np.linspace(780, 820, 2001) * nm
T = np.asarray(tmmax.spectrum(line_filter, wl).T[0])
print(wl[T.argmax()] / nm, T.max())

laser_line = design.formula_to_stack(
    "(H L)^8 H", symbols={"H": "TiO2", "L": "SiO2"}, wavelength0=633 * nm, incident="Air", substrate=1.52, written_from="incident"
)  # formulas in papers often start at the substrate: "substrate"
print(float(tmmax.spectrum(laser_line, [633 * nm]).R[0, 0]))
```

## Your own objective

Any function of `spectrum` can be minimized with any optimizer that takes gradients.

```python
from scipy.optimize import minimize  # pip install "tmmax[fit-scipy]"

wl = np.linspace(400, 700, 61) * nm
base = tmmax.tabulate(tmmax.make_stack(["Air", "SiO2", "TiO2", "SiO2", "TiO2", 1.52], [90 * nm, 110 * nm, 30 * nm, 15 * nm]), wl)


@jax.jit
@jax.value_and_grad
def loss(d_nm):  # nanometres keep the numbers near 1 to 100: optimizers need that
    return 100 * tmmax.spectrum(base.with_thickness(d_nm * 1e-9), wl).R.mean()


fit = minimize(
    lambda x: [np.asarray(v, float) for v in loss(x)], np.asarray(base.thickness) * 1e9, jac=True, bounds=[(5, 300)] * 4, method="L-BFGS-B"
)
print(fit.x, fit.fun)  # thicknesses in nm, mean R in percent
```

## Fit a measured spectrum

```python
from tmmax import fit, io
from tmmax.materials import Cauchy
from tmmax.optim import Param

# A made-up measurement, so that the example runs: a film of 420 nm with 0.2 % noise. With real data start at io.read_csv.
wl = np.linspace(450, 1000, 120) * nm
film = tmmax.make_stack(["Air", Cauchy(a=1.9, b_um2=0.02), "SiO2"], [420 * nm])
T = 100 * np.asarray(tmmax.spectrum(film, wl, polarization="u").T[0]) + np.random.default_rng(0).normal(0, 0.2, wl.size)
np.savetxt("film.csv", np.c_[wl / nm, 0 * wl, T, 0 * wl + 0.2], delimiter=",", header="wavelength[nm],angle[deg],T[%],sigma_T[%]", comments="")

data = io.read_csv("film.csv")  # the header gives the units
model_stack = tmmax.make_stack(["Air", Cauchy(a=1.7, b_um2=0.01), "SiO2"], [300 * nm])
print(fit.list_parameters(model_stack))  # the names that can be free
free = {
    "thickness[0]": Param(lower=50 * nm, upper=2 * um, scale=nm),
    "materials[1].a": Param(lower=1.3, upper=2.5),
    "materials[1].b_um2": Param(lower=0.0, upper=0.1),
}
model = fit.make_model(model_stack, free, quantity="T", polarization="u", paired=True)
result = fit.least_squares(model, data, scan={"thickness[0]": np.linspace(100, 1000, 60) * nm})  # scan: thickness fits have many minima
print(fit.format_report(result))  # values, standard errors, correlations, warnings
```

Report the standard errors and the warnings with the values. Without `scan=` a thickness fit often ends in a wrong fringe order.

## Ellipsometry

```python
from tmmax import ellipsometry

oxide = tmmax.make_stack(["Air", 1.457, 3.882 + 0.019j], [50 * nm])  # SiO2 on silicon at 633 nm
out = ellipsometry.evaluate(oxide, [633 * nm], [70 * deg])
print(ellipsometry.to_degrees(out.psi), ellipsometry.to_degrees(out.delta))  # 22.85 and 95.87 degrees
```

## Fields and absorption per layer

```python
from tmmax import fields

absorber = tmmax.make_stack([1.0, 2.0 + 0.01j, 3.9 + 0.02j, 0.1 + 5j], [80 * nm, 300 * nm])
wl, angles = np.linspace(500, 700, 41) * nm, np.array([0, 30]) * deg
A = fields.layer_absorption(absorber, wl, angles, polarization="u")  # A.A has the shape (n_angles, n_wl, n_layers)
profile = fields.field_profile(absorber, wl, angles, polarization="p", points_per_layer=100)  # profile.z, profile.intensity (|E|^2 / |E0|^2)
```

## Solar cell

```python
from tmmax import fields, pv

wl = np.linspace(300, 800, 251) * nm
cell = tmmax.make_stack(
    ["Air", "SodaLime_Rubin1985_clear", "ITO", "TiO2", "MAPbI3_Phillips2015", "Ag_JohnsonChristy1972", "Air"],
    [1e-3, 110 * nm, 30 * nm, 400 * nm, 100 * nm],
    incoherent=[True, False, False, False, False],  # 1 mm of glass in front
)
A = fields.layer_absorption(cell, wl, polarization="u")
current = pv.short_circuit_current(A, wl, active_layers=3)  # AM1.5G, every absorbed photon counts; layers count from 0
losses = pv.current_loss_breakdown(A, wl, active_layers=3)
print(pv.to_mA_per_cm2(current))  # currents are in A/m^2; this converts
print(pv.loss_rows(losses, ["glass", "ITO", "TiO2", "perovskite", "silver"]))  # mA/cm^2, where the rest of the light goes
```

Do not take `"SiO2"` for the glass: that table is an evaporated film, and 1 mm of it absorbs all light.

## Colour

```python
from tmmax import color

oxide_on_si = tmmax.make_stack(["Air", "SiO2_Malitson1965", "Si_Green2008"], [300 * nm])
look = color.color_report(oxide_on_si, rgb_space="sRGB")  # D65, 2 degree observer, unpolarized light
print(look.Lab, look.rgb, look.in_gamut)
```

## Production errors

```python
from tmmax import manufacturing as mfg

coating = tmmax.make_stack(["Air", *["TiO2", "SiO2"] * 8, 1.52], [58 * nm, 94 * nm] * 8)
wl = np.linspace(450, 650, 201) * nm
errors = mfg.quartz_crystal_errors(tooling_sigma_rel=0.01, noise_sigma_m=0.2 * nm)
mc = mfg.monte_carlo_spectrum(coating, wl, None, errors, jax.random.key(0), n_samples=1000)
mc.mean.R, mc.std.R, mc.quantiles.R
```

## Dispersive mirror

Use smooth materials (a Sellmeier or Cauchy model, not a table): GD and GDD are derivatives.

```python
from tmmax import ultrafast
from tmmax.materials import presets

silica = presets.fused_silica_malitson1965()
pulse_mirror = tmmax.make_stack(["Air", *[2.3, silica] * 20, 1.52], [87 * nm, 138 * nm] * 20)
d = ultrafast.dispersion(pulse_mirror, np.linspace(740, 860, 121) * nm, angles=[0.0], orders=(1, 2, 3))
d.gd, d.gdd, d.tod  # fs, fs^2, fs^3
```

## Converging beam and slit

```python
from tmmax import measurement

beam = measurement.cone_quadrature(measurement.half_angle_from_fnumber(4.0))  # an f/4 cone
setup = measurement.Measurement(cone=beam, bandwidth=measurement.slit_quadrature(2 * nm))  # and a slit of 2 nm
seen = measurement.measure(measurement.stack_forward, line_filter, np.linspace(780, 820, 401) * nm, setup)
print(float(seen.max()))  # the line is lower and wider than T.max() above
```

## Surface plasmon sensor

```python
from tmmax import plasmonics

chip = tmmax.make_stack([1.515, 0.18344 + 3.4332j, 1.333], [50 * nm])  # glass, gold, water at 633 nm
sensor = plasmonics.make_sensor(chip, wavelength=633 * nm)
angle = plasmonics.find_resonance(72 * deg, sensor)
print(np.rad2deg(float(angle)), np.rad2deg(float(plasmonics.resonance_sensitivity(angle, sensor))))  # degrees, degrees per refractive index unit
```

## Many stacks at once

For scans, global searches and training data.

```python
from tmmax import batch, materials

library = [materials.constant(1.45), materials.constant(1.8), materials.constant(2.3)]
stacks = batch.random_stacks(jax.random.key(0), n_stacks=1000, n_layers=(2, 12), materials=library, thickness_range=(10 * nm, 200 * nm))
spectra = batch.spectrum_batch(stacks, np.linspace(400, 800, 101) * nm, chunk_size=256)
spectra.R.shape  # (1000, 1, 101): stacks, angles, wavelengths
```

## Plot and save

```python
from tmmax import plot

wl = np.linspace(400, 800, 401) * nm
fig, ax = plot.plot_spectrum(wl, tmmax.spectrum(best, wl, polarization="u"), quantities=("R",))
fig.savefig("reflectance.png", dpi=200)
R = tmmax.spectrum(best, wl, polarization="u").R[0]
np.savetxt("reflectance.csv", np.c_[wl / nm, R], delimiter=",", header="wavelength_nm,R", comments="")
```

## Command line

For a quick table without Python code:

```bash
tmmax template -o stack.yaml     # an example to edit: media, thicknesses, sweep
tmmax validate stack.yaml
tmmax run stack.yaml -o result.csv --x64
tmmax info Au_JohnsonChristy1972
```
