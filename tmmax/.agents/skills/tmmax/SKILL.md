---
name: tmmax
description: Simulate, design and fit thin-film optics in Python with tmmax, a JAX transfer-matrix library. Covers reflectance, transmittance, absorptance and phase of multilayer stacks, anti-reflection coatings, dielectric and metal mirrors, filters, solar cells, structural colour, ellipsometry, fitting of thickness and n,k, tolerances, plasmonics, OLEDs and dispersive mirrors. Use when a task mentions thin films, optical coatings, multilayers, refractive index data, thin-film interference or the transfer matrix method (TMM), or when code imports tmmax.
license: MIT
compatibility: Python 3.11 or newer and tmmax 2.0.0 or newer.
---

# tmmax

Optics of planar multilayers. Everything is differentiable and runs on CPU and GPU.

## 0. Check the version

```bash
python -c "import tmmax; print(tmmax.__version__)"
```

This guide needs 2.0.0 or newer. An older release has another API, and 1.1.4 gives wrong results for stacks of two or more layers. Upgrade with
`pip install -U tmmax`, or install the source with `pip install "git+https://github.com/bahremsd/tmmax"`.

## 1. The pattern for every task

```python
import jax

jax.config.update("jax_enable_x64", True)  # double precision; must come before any array is made

import numpy as np
import tmmax
from tmmax.units import deg, nm

stack = tmmax.make_stack(["Air", "MgF2", "TiO2", 1.52], thickness=[95 * nm, 12 * nm])  # from the side of the light to the exit side
wavelengths = np.linspace(400, 800, 401) * nm
angles = np.array([0, 30, 60]) * deg

tmmax.validate.check_inputs(stack, wavelengths, angles)  # catches nm instead of metres, degrees, missing data
result = tmmax.spectrum(stack, wavelengths, angles, polarization="u")  # "s", "p", "u" (unpolarized) or "both"
result.R, result.T, result.A  # shape (n_angles, n_wavelengths); A = 1 - R - T
```

`make_stack` reads names and checks values. `spectrum` is a pure function of arrays. Nearly every other module takes the same `stack`.

## 2. Rules that are easy to get wrong

1. **Metres and radians everywhere.** `tmmax.units` has `nm`, `um`, `mm`, `deg`. `spectrum` itself does not check units, `check_inputs` does.
2. **N layers need N + 2 media and N thicknesses.** The first and the last medium are half-spaces without thickness.
3. **The last medium is not a plate.** `[..., 1.52]` means glass that never ends: its back side reflects nothing. For a real 1 mm substrate make it a layer, put
   `"Air"` behind it and mark it incoherent: `make_stack(["Air", "TiO2", 1.52, "Air"], [60 * nm, 1e-3], incoherent=[False, True])`.
4. **Index `n + 1j * k` with `k > 0` for absorption.** `n - 1j * k` is gain and gives R and T far above 1, without an error.
5. **The default is s-polarized light at normal incidence.** At oblique incidence choose the polarization on purpose. For lamps and sunlight it is `"u"`.
6. **`r` and `t` are `None`** for `"u"` and for stacks with incoherent layers. Ask for `"s"`, `"p"` or `"both"` if you need phases.
   `"both"` returns `result.s` and `result.p`.
7. **A string is measured data, a number is a constant index.** `"TiO2"` and `2.4` are different materials. Metals have names with the source, such as
   `"Au_JohnsonChristy1972"`; there is no `"Au"`. `spectrum` uses the last value outside a table silently, `check_inputs` warns. Two traps: `"Si"` has no data in
   the visible (use `"Si_Green2008"`), and `"SiO2"` is a film with small k, so 1 mm of it is black (use `"NBK7_Schott"` or `1.52` for a glass plate).
8. **A thick coherent layer aliases.** Layers of more than about 10 µm belong to `incoherent=True`, or need a very fine wavelength grid.
9. **Keep metals and layers beyond total reflection coherent**, also thick ones. As incoherent layers they can give R above 1.
10. **Single precision is the default of JAX.** It is good to about 1e-5 in R and T. Use double precision for phases, fits, deep stacks and very small T.

## 3. Fast code

- Pass whole arrays of wavelengths and angles. Never loop over them in Python.
- `make_stack` cannot run inside `jit`, `grad` or `vmap`. Build the stack once and change it inside with `stack.with_thickness(d)` or `stack.with_materials([...])`.
- The first call compiles (seconds). Later calls with the same shapes take microseconds to milliseconds, also for other thicknesses.

```python
ready = tmmax.tabulate(stack, wavelengths)  # n and k on this grid, once


@jax.jit
def mean_reflectance(thickness):
    return tmmax.spectrum(ready.with_thickness(thickness), wavelengths).R.mean()


mean_reflectance(stack.thickness)
jax.grad(mean_reflectance)(stack.thickness)  # exact gradient
jax.vmap(mean_reflectance)(stack.thickness * np.linspace(0.9, 1.1, 50)[:, None])  # 50 coatings at once
```

`paired=True` solves `(wavelength_i, angle_i)` pairs. `chunk_size=` limits the memory of large grids. `tmmax.batch` handles stacks with different numbers of layers.

## 4. Check the result before you report it

```python
from tmmax.diagnostics import describe, diagnostics

assert np.all(result.R >= 0) and np.all(result.T >= 0) and np.all(result.A > -1e-6)  # energy; A is 0 for lossless materials
print(describe(diagnostics(stack, wavelengths, angles), wavelengths=wavelengths))  # [] is good; it names opaque layers and doubtful points
tmmax.validate.check_stack_grid(stack, wavelengths, angles)  # warns when the grid is too coarse for the fringes
```

Compare with something you know: a bare surface of index n reflects `((n - 1) / (n + 1))**2`, and a quarter-wave layer with `n = sqrt(n_substrate)` reflects nothing at
its design wavelength. Tell the user what you assumed: the data set of every material, the polarization, and how you treated the substrate.

## 5. Find materials

```python
tmmax.io.search("gold")  # looks in names, sources and comments
print(tmmax.io.describe("Au_JohnsonChristy1972"))  # source, range of wavelengths, warnings
print(tmmax.materials.nk(tmmax.io.load_builtin("TiO2"), wavelengths[:2]))
```

Never invent n and k. If no data set fits, ask the user, or say clearly that you use a constant index. All packaged materials with range, index and warnings:
[references/material_table.md](references/material_table.md). Own tables, dispersion formulas, mixtures and refractiveindex.info:
[references/materials.md](references/materials.md).

## 6. Where to go for a task

| task | module | example |
|---|---|---|
| anti-reflection coating, mirror, filter, optimisation | `tmmax.design` | [recipes.md](references/recipes.md#design-a-coating) |
| fit thickness, n and k to a measurement | `tmmax.fit`, `tmmax.optim` | [recipes.md](references/recipes.md#fit-a-measured-spectrum) |
| ellipsometry (Psi, Delta) | `tmmax.ellipsometry` | [recipes.md](references/recipes.md#ellipsometry) |
| field in the stack, absorption per layer | `tmmax.fields` | [recipes.md](references/recipes.md#fields-and-absorption-per-layer) |
| solar cells (Jsc, EQE, tandem) | `tmmax.pv` | [recipes.md](references/recipes.md#solar-cell) |
| colour of a coating | `tmmax.color` | [recipes.md](references/recipes.md#colour) |
| production errors, yield, monitoring | `tmmax.manufacturing` | [recipes.md](references/recipes.md#production-errors) |
| GD, GDD, chirped mirrors | `tmmax.ultrafast` | [recipes.md](references/recipes.md#dispersive-mirror) |
| converging beam, slit, real instruments | `tmmax.measurement` | [recipes.md](references/recipes.md#converging-beam-and-slit) |
| surface plasmon sensor | `tmmax.plasmonics` | [recipes.md](references/recipes.md#surface-plasmon-sensor) |
| thermal emission, radiative cooling | `tmmax.thermal` | `help(tmmax.thermal)` |
| birefringent layers, guided modes, OLEDs, X-ray reflectivity, pulses | `tmmax.experimental` | names may still change |
| plots | `tmmax.plot` | every function returns `(fig, ax)` |

**Do not guess function names.** All public names with their arguments are in [references/api.md](references/api.md). Search in it instead of
reading it, with `grep -n "cone" api.md` or `tmmax guide api --find cone`, and use `help(...)` for units and shapes.

## 7. Coming from other code

| you may expect | in tmmax |
|---|---|
| Byrnes `coh_tmm(pol, n_list, d_list, th_0, lam_vac)` with `inf` at both ends | `make_stack(n_list, d_list[1:-1])` and `spectrum`; no `inf`. `tmmax.compat.tmm` has the old names |
| one wavelength per call in a loop | one call with all wavelengths and angles |
| `tmm_fast`, PyMoosh | the migration guides in the documentation |
| `from tmmax.tmm import tmm; tmm(material_list, thickness_list, ...)` | still works and returns `(R, T)`. Use `make_stack` and `spectrum` for new code |

Documentation: https://tmmax.readthedocs.io
