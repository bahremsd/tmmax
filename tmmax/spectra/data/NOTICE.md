# Packaged spectra

`astm_g173_03.npy` / `.csv`: ASTM G173-03 reference spectra derived from SMARTS v. 2.9.2, 280 to 4000 nm,
2002 rows. Columns: wavelength (nm), extraterrestrial, global on a 37 degree tilted surface (AM1.5G), direct
plus circumsolar (AM1.5D), each in W m^-2 nm^-1. The extraterrestrial column stops at 4000 nm, so its total is
1347.9 W/m^2 and not the ASTM E490 AM0 total of about 1366 W/m^2.

- Origin: "Reference Air Mass 1.5 Spectra", National Renewable Energy Laboratory (NREL),
  https://www.nrel.gov/grid/solar-resource/spectra-am1.5.html
- Copied from `pvlib/data/ASTMG173.csv` of pvlib-python 0.16.2 (BSD-3-Clause, Copyright pvlib python
  contributors), which was copied from the spreadsheet distributed by NREL. Retrieved 2026-12-31.
- sha256 of that source file: `91964ac23c0ec82dbbda4a7f160a5f5faf551dfe18ffae7e2446d74b57ee7859`
- NREL distributes the data with a disclaimer of warranty and asks to be credited; it gives no explicit licence.
- Rebuild with `tools/build_spectra_data.py`.
