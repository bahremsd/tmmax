# Materials

A medium is a name, a number or a material object. Every block here continues the one before it.

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import tmmax
from tmmax import io, materials as mat
from tmmax.units import nm

wl = np.linspace(400, 800, 201) * nm
film = mat.from_arrays([400, 600, 800], [1.95, 1.90, 1.88], [0.01, 0.0, 0.0], unit="nm", name="my film")  # wavelength, n, k
stack = tmmax.make_stack(["Air", "Ag_Jiang2016", 2.1 + 0.01j, film, mat.Cauchy(a=1.45, b_um2=0.0035)], [20 * nm, 50 * nm, 80 * nm])
```

## Choose a data set

[material_table.md](material_table.md) lists all packaged materials with their range, their index at 550 nm and warnings. In Python:

```python
[m.name for m in io.list_materials(query="SiO2", covers_wavelength_m=(400 * nm, 1550 * nm))]
info = io.describe("Si_Green2008")  # print it: source, range, licence, warnings
index = mat.nk(io.load_builtin("TiO2"), wl)  # complex array n + ik
tmmax.validate.check_inputs(stack, wl)  # warns when a table does not cover the wavelengths
```

Traps:

| wanted | wrong | right |
|---|---|---|
| silicon in the visible | `"Si"` starts at 2 µm; its end value is used silently | `"Si_Green2008"`, `"Si_Schinke2015"` |
| a glass plate of 1 mm | `"SiO2"` is a film with k near 0.002: 1 mm is black | `"NBK7_Schott"`, `"SodaLime_Rubin1985_clear"`, `"SiO2_Malitson1965"` or a number such as `1.52` |
| gold, silver, aluminium, copper | `"Au"`, `"Ag"`, `"Al"`, `"Cu"` do not exist | `"Au_JohnsonChristy1972"`, `"Ag_Jiang2016"`, `"Al_McPeak2015"`, `"Cu_McPeak2015"` |
| tantala or silica with low loss | `"Ta2O5"`, `"SiO2"` | `"Ta2O5_evap_Franta2015"`, `"SiO2_sputter_Lemarchand2013"` |
| MgF2 with low loss | `"MgF2"` was made for the far ultraviolet | `"MgF2_Dodge1984_o"` or `1.38` |

Films differ from crystals and from one deposition process to the next. If the exact index matters, ask the user for measured data.

## Own data

```python
np.savetxt("film.txt", [[400, 1.9, 0.02], [600, 1.85, 0.0], [800, 1.83, 0.0]])  # wavelength in nm, n, k
mine = io.from_file("film.txt", unit="nm", columns=("wl", "n", "k"))
strict = mat.from_arrays([400, 800], [1.9, 1.8], unit="nm", extrapolation="nan")  # nan outside the table instead of the last value
glass = mat.constant(1.52)  # the same as the number 1.52
```

`io.save_user_material(mine, "MyFilm")` stores it in the user's data folder; after that `"MyFilm"` works as a name. Do this only if the user wants it.

## Dispersion formulas

Smooth, with parameters that can be fitted. Energies are in eV, wavelengths in µm where the name says so.

```python
mat.Cauchy(a=1.45, b_um2=0.0035)  # transparent films: a + b / wavelength^2
mat.Sellmeier(b=[1.03961212, 0.231792344, 1.01046945], c_um2=[0.00600069867, 0.0200179144, 103.560653])  # glasses; this is N-BK7
mat.DrudeLorentz(eps_inf=3.9, plasma_eV=1.9, gamma_drude_eV=0.1)  # metals and transparent conductors
mat.TaucLorentz(eps_inf=1.2, eg_eV=1.6, a_eV=[120.0], e0_eV=[3.6], c_eV=[2.0])  # amorphous semiconductors
```

Also: `cody_lorentz`, `mat.presets`, `smooth_material` (a smooth copy of a table), `kk_check` (do n and k of a table belong together?).

## Mixtures

```python
porous = mat.porous(mat.constant(1.46), 0.3)  # 30 % pores
blend = mat.mixture([io.load_builtin("TiO2"), io.load_builtin("SiO2_Malitson1965")], [0.4, 0.6], model="bruggeman")
```

`composition_series` (alloys), `temperature_series` and `at_temperature` (heat), `PhaseChange` (VO2, GST) work the same way.

## refractiveindex.info

Needs `pip install "tmmax[rii]"` and the network for the first use of a page. Then it comes from a cache. The release is fixed, so results can be repeated.

```text
stack = tmmax.make_stack(["Air", "ref.info-[main, Au, Johnson]", 1.52], [30 * nm])
gold = io.load_rii("main", "Au", "Johnson")          # shelf, book, page
io.search("Au", allow_network=True)                  # finds pages
```

## Fitted or optimized n and k

All numbers of a material are leaves of the stack, so gradients reach them:

```python
base = tmmax.make_stack(["Air", mat.Cauchy(a=1.9, b_um2=0.02), 1.52], [300 * nm])


def mean_T(p):
    film = mat.Cauchy(a=p[0], b_um2=p[1])
    return tmmax.spectrum(base.with_materials([base.materials[0], film, base.materials[2]]), wl).T.mean()


jax.grad(mean_T)(np.array([1.9, 0.02]))
```

To fit them to a measurement use `tmmax.fit`, see [recipes.md](recipes.md#fit-a-measured-spectrum).
