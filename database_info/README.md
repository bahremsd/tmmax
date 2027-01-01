# **Database Information**

tmmax ships 71 data sets in two groups:

- [35 materials of version 1.0](#materials-of-version-10), such as `"TiO2"`. Files: `tmmax/nk_data/`. Their numbers never change.
- [36 newer data sets](#data-sets-named-by-author-and-year), such as `"TiO2_ALD_Siefke2016"`. Files: `tmmax/materials/data/`. All of them come from the database
  of [refractiveindex.info](https://refractiveindex.info/), release `v2026-05-24`, which is in the public domain (CC0-1.0). Please cite the original papers below.

The same information in Python: `print(tmmax.io.describe("TiO2_ALD_Siefke2016"))`.

## Known limits

Some bundled tables are too lossy for low-loss coating work even inside their measured range,
and some end before common wavelengths, so values outside are silently clamped. See the
[Data limits and advisories](https://tmmax.readthedocs.io/en/latest/user_guide/data_limits.html)
page before using `SiO2`, `Ta2O5`, `MgF2`, `LaF3`, `CeF3`, `ZnS` or `Si`.

## Materials of version 1.0

- **Air**

    _E. R. Peck and K. Reeder. Dispersion of air. J. Opt. Soc. Am. 62, 958-962 (1972)_ [doi](https://doi.org/10.1364/JOSA.62.000958)

    **COMMENTS: "Standard air: dry air at 15 °C, 101.325 kPa and with 450 ppm CO2 content."**

- **Al2O3** 

    _S. V. Zhukovsky, A. Andryieuski, O. Takayama, E. Shkondin, R. Malureanu, F. Jensen, A. V. Lavrinenko. Experimental demonstration of effective medium approximation breakdown in deeply subwavelength all-          dielectric multilayers, Phys. Rev. Lett. 115, 177402 (2015)_ [doi](https://doi.org/10.1103/PhysRevLett.115.177402)  
    
    **COMMENTS: "Numerical data kindly provided by Osamu Takayama"**

- **ALON**

    T. M. Hartnett et al.. Optical properties of ALON (aluminum oxynitride), IR Phys. Technol, 39, 203-211 (1998) [doi](https://doi.org/10.1016/S1350-4495(98)00007-3) 
    
    **COMMENTS: "Nitrogen content: 5.88 at.%"**

- **CaF2**
  
    Q. Zheng, X. Wang, D. Thompson. Temperature-dependent optical properties of monocrystalline CaF₂, BaF₂, and MgF₂. [doi](https://doi.org/10.1364/OME.496246)

    **COMMENTS: "The supplementary materials of the original publication contain coefficients of the Sellmeier formula for multiple temperatures in the range of 21  °C to 368  °C."**

- **CdS** 

    R. E. Treharne, A. Seymour-Pierce, K. Durose, K. Hutchings, S. Roncallo, D. Lane, Optical design and fabrication of fully sputtered CdTe/CdS solar cells [doi](https://doi.org/10.1088/1742-6596/286/1/012038)
    
    **COMMENTS: "A CdS film was deposited on to a soda-lime glass substrate using RF magnetron sputtering. A variable-angle ellipsometer was used to take amplitude and phase change measurements. The refractive       index and extinction coefficient was extracted from a multi-oscillator model fit to the ellipsometry data, as a function of wavelength, from 300 to 1500 nm"**

- **CdTe**

    R. E. Treharne, A. Seymour-Pierce, K. Durose, K. Hutchings, S. Roncallo, D. Lane, Optical design and fabrication of fully sputtered CdTe/CdS solar cells [doi](https://doi.org/10.1088/1742-6596/286/1/012038)
    
    **COMMENTS: "sample description not documented (previous text repeated the CdS entry)"**

- **CeF3**

    Luis V. Rodríguez-de Marcos, Juan I. Larruquert, José A. Méndez, and José A. Aznárez, "Self-consistent optical constants of MgF2, LaF3, and CeF3 films," Opt. Mater. Express 7, 989-1006 (2017) [doi](https://doi.org/10.1364/OME.7.000989)

    **COMMENTS: "40 nm film prepared by evaporation from tungsten boat at 250  °C"**

- **Ge**

    Tatiana Amotchkina, Michael Trubetskov, Daniel Hahner, and Vladimir Pervak, "Characterization of e-beam evaporated Ge, YbF3, ZnS, and LaF3 thin films for laser-oriented coatings," Appl. Opt. 59, A40-A47 (2020) [doi](https://doi.org/10.1364/AO.59.000A40)

    **COMMENTS: "0.42 µm Ge_3 film deposited on 1 mm thick ZnSe substratee by e-beam evaporation at 120  °C substrate temperature."**

- **HfO2**

    T.J. Bright, J.I. Watjen, Z.M. Zhang, C. Muratore, A.A. Voevodin, Optical properties of HfO2 thin films deposited by magnetron sputtering: From the visible to the far-infrared, Thin Solid Films, Volume 520, Issue 22, 2012, Pages 6793-6802, ISSN 0040-6090. [doi](https://doi.org/10.1016/j.tsf.2012.07.037)

    **COMMENTS: "Thin hafnia films of thicknesses from about 180 to 500 nm deposited on Si substrates using reactive magnetron sputtering."**

- **ITO**

    Minenkov, A., Hollweger, S., Duchoslav, J., Erdene-Ochir, O., Weise, M., Ermilova, E., ... & Schiek, M. (2024). Monitoring the electrochemical failure of indium tin oxide electrodes via operando ellipsometry complemented by electron microscopy and spectroscopy. ACS Applied Materials & Interfaces, 16(7), 9517-9531. [doi](https://doi.org/10.1021/acsami.3c17923)

    **COMMENTS: "Numerical data kindly provided by Manuela Schiek"**

- **Kischkat_Al2O3**

    J. Kischkat, S. Peters, B. Gruska, M. Semtsiv, M. Chashnikova, M. Klinkmüller, O. Fedosenko, S. Machulik, A. Aleksandrova, G. Monastyrskyi, Y. Flores, W. T. Masselink, Mid-infrared optical properties of thin films of aluminum oxide, titanium dioxide, silicon dioxide, aluminum nitride, and silicon nitride, Applied optics, 51. Jg., Nr. 28, 2012, S. 6789-6798. [doi](https://doi.org/10.1364/AO.51.006789)

    **COMMENTS: "497-nm single layer on Si substrate. Prepared by room temperature reactive sputter deposition using Al target and 2.0 SCCM O<sub>2</sub> flux."**

- **Kischkat_AlN**

    J. Kischkat, S. Peters, B. Gruska, M. Semtsiv, M. Chashnikova, M. Klinkmüller, O. Fedosenko, S. Machulik, A. Aleksandrova, G. Monastyrskyi, Y. Flores, W. T. Masselink, Mid-infrared optical properties of thin films of aluminum oxide, titanium dioxide, silicon dioxide, aluminum nitride, and silicon nitride, Applied optics, 51. Jg., Nr. 28, 2012, S. 6789-6798. [doi](https://doi.org/10.1364/AO.51.006789)

    **COMMENTS: "297-nm single layer on Si substrate. Prepared by room temperature reactive sputter deposition using Al target and 2.0 SCCM N<sub>2</sub> flux at 300 W plasma power."**

- **Kischkat_Si3N4**

    J. Kischkat, S. Peters, B. Gruska, M. Semtsiv, M. Chashnikova, M. Klinkmüller, O. Fedosenko, S. Machulik, A. Aleksandrova, G. Monastyrskyi, Y. Flores, W. T. Masselink, Mid-infrared optical properties of thin films of aluminum oxide, titanium dioxide, silicon dioxide, aluminum nitride, and silicon nitride, Applied optics, 51. Jg., Nr. 28, 2012, S. 6789-6798. [doi](https://doi.org/10.1364/AO.51.006789)

    **COMMENTS: "437-nm single layer on Si substrate. Prepared by room temperature reactive sputter deposition using Si target and 2.0 SCCM N<sub>2</sub> flux at 300 W plasma power."**

- **Kischkat_SiO2**

    J. Kischkat, S. Peters, B. Gruska, M. Semtsiv, M. Chashnikova, M. Klinkmüller, O. Fedosenko, S. Machulik, A. Aleksandrova, G. Monastyrskyi, Y. Flores, W. T. Masselink, Mid-infrared optical properties of thin films of aluminum oxide, titanium dioxide, silicon dioxide, aluminum nitride, and silicon nitride, Applied optics, 51. Jg., Nr. 28, 2012, S. 6789-6798. [doi](https://doi.org/10.1364/AO.51.006789)

    **COMMENTS: "510-nm single layer on Si substrate. Prepared by room temperature reactive sputter deposition using Si target and 2.0 SCCM O<sub>2</sub> flux."**

- **Kischkat_TiO2**

    J. Kischkat, S. Peters, B. Gruska, M. Semtsiv, M. Chashnikova, M. Klinkmüller, O. Fedosenko, S. Machulik, A. Aleksandrova, G. Monastyrskyi, Y. Flores, W. T. Masselink, Mid-infrared optical properties of thin films of aluminum oxide, titanium dioxide, silicon dioxide, aluminum nitride, and silicon nitride, Applied optics, 51. Jg., Nr. 28, 2012, S. 6789-6798. [doi](https://doi.org/10.1364/AO.51.006789)

    **COMMENTS: "352-nm single layer on Si substrate. Prepared by room temperature reactive sputter deposition using TiO<sub>2</sub> target."**

- **LaF3**

    Luis V. Rodríguez-de Marcos, Juan I. Larruquert, José A. Méndez, and José A. Aznárez, "Self-consistent optical constants of MgF2, LaF3, and CeF3 films," Opt. Mater. Express 7, 989-1006 (2017) [doi](https://doi.org/10.1364/OME.7.000989)

    **COMMENTS: "40 nm film prepared by evaporation from tungsten boat at 250  °C"**

- **LiF** 

    H. H. Li; Refractive index of alkali halides and its wavelength and temperature derivatives. J. Phys. Chem. Ref. Data 1 April 1976; 5 (2): 329–528. [doi](https://doi.org/10.1063/1.555536)

    **COMMENTS: "297 K (24  °C)"**

- **MgF2**

    Luis V. Rodríguez-de Marcos, Juan I. Larruquert, José A. Méndez, and José A. Aznárez, "Self-consistent optical constants of MgF2, LaF3, and CeF3 films," Opt. Mater. Express 7, 989-1006 (2017) [doi](https://doi.org/10.1364/OME.7.000989)

    **COMMENTS: "40 nm film prepared by evaporation from tungsten boat at 250  °C"**

- **MgO**

    R. E. Stephens and I. H. Malitson. Index of refraction of magnesium oxide [doi](https://doi.org/10.6028/jres.049.025)

    **COMMENTS: "23.3  °C. Formula for entire transmission range; use the other formula for  more accurate index values in the visible."**

- **NaF** 

    H. H. Li. Refractive index of alkali halides and its wavelength and temperature derivatives [doi](https://doi.org/10.1063/1.555536)

    **COMMENTS: "297 K (24 °C)."**

- **Nb2O5** 

    Gao L, Lemarchand F, Lequime M. Exploitation of multiple incidences spectrometric measurements for thin film reverse engineering. Opt Express. 2012 Jul 2;20(14):15734-51. PMID: 22772265. [doi](https://doi.org/10.1364/OE.20.015734)

    **COMMENTS: "500-nm monolayer deposited on BK7 substrate using the magnetron sputtering technique."**

- **PbF2**

    Malitson, I. H., and M. J. Dodge. "Refraction and dispersion of lead fluoride." Journal of the Optical Society of America. Vol. 59. No. 4. CIRCULATION FULFILLMENT DIV, 500 SUNNYSIDE BLVD, WOODBURY, NY 11797-2999: AMER INST PHYSICS, 1969.

    **COMMENTS: "as cited in Handbook of Optics, 2nd edition, Vol. 2. McGraw-Hill 1994, ISBN 10: 0070479747"**

- **Sc2O3**

    Belosludtsev, A., Juškevičius, K., Ceizaris, L., Samuilovas, R., Stanionytė, S., Jasulaitienė, V., … & Kičas, S. (2018). Correlation between stoichiometry and properties of scandium oxide films prepared by reactive magnetron sputtering. Applied Surface Science, 427, 312-318. [doi](https://doi.org/10.1016/j.apsusc.2017.08.068)

    **COMMENTS: "Stoichiometric 270 ±5 nm film on SiO<sub>2</sub> substrate."**

- **Si** 

    E. Shkondin, O. Takayama, M. E. Aryaee Panah, P. Liu, P. V. Larsen, M. D. Mar, F. Jensen, and A. V. Lavrinenko, "Large-scale high aspect ratio Al-doped ZnO nanopillars arrays as anisotropic metamaterials," Opt. Mater. Express 7, 1606-1627 (2017) [doi](https://doi.org/10.1364/OME.7.001606)

    **COMMENTS: "Numerical data kindly provided by Osamu Takayama, Bulk silicone"**

- **Si3N4**

    **SOURCE: source not documented.**

    **COMMENTS: "source not documented. The table extends beyond its source range; the extension point is not located yet."**

- **SiO** 

    G. Hass and C. D. Salzberg. Optical properties of silicon monoxide in the wavelength region from 0.24 to 14.0 microns [doi](https://doi.org/10.1364/JOSA.44.000181)

    **COMMENTS: "Data points extracted from a figure"**

- **SiO2** 

    Luis V. Rodríguez-de Marcos, Juan I. Larruquert, José A. Méndez, and José A. Aznárez, "Self-consistent optical constants of SiO2 and Ta2O5 films," Opt. Mater. Express 6, 3622-3637 (2016)[doi](https://doi.org/10.1364/OME.6.003622)

    **COMMENTS: "Oxide films were deposited by reactive electron-beam evaporation onto various sorts of substrates at 300 °C"**

- **SrF2**

    H. H. Li. Refractive index of alkaline earth halides and its wavelength and temperature derivatives. [doi](https://doi.org/10.1063/1.555616)

    **COMMENTS: "293 K (20 °C)"**

- **Ta2O5**

    Luis V. Rodríguez-de Marcos, Juan I. Larruquert, José A. Méndez, and José A. Aznárez, "Self-consistent optical constants of SiO2 and Ta2O5 films," Opt. Mater. Express 6, 3622-3637 (2016)[doi](https://doi.org/10.1364/OME.6.003622)

    **COMMENTS: "Oxide films were deposited by reactive electron-beam evaporation onto various sorts of substrates at 300 °C"**

- **Te** 

    Arkadiusz Ciesielski, Lukasz Skowronski, Wojciech Pacuski, Tomasz Szoplik, Permittivity of Ge, Te and Se thin films in the 200–1500 nm spectral range. Predicting the segregation effects in silver, Materials Science in Semiconductor Processing, Volume 81, 2018, Pages 64-67, ISSN 1369-8001[doi](https://doi.org/10.1016/j.mssp.2018.03.003)

    **COMMENTS: "30 nm-thick tellurium film deposited directly on SiO<sub>2</sub> substrate"**

- **TiO2** 

    S. V. Zhukovsky, A. Andryieuski, O. Takayama, E. Shkondin, R. Malureanu, F. Jensen, A. V. Lavrinenko. Experimental demonstration of effective medium approximation breakdown in deeply subwavelength all-dielectric multilayers [doi](https://doi.org/10.1103/PhysRevLett.115.177402)

    **COMMENTS: "20 nm thick films on Si substrate deposited by atomic layer deposition (ALD) at 120 °C deposition temperature."**

- **Y2O3** 

    Y. Nigara. Measurement of the optical constants of yttrium oxide [doi](https://doi.org/10.1143/JJAP.7.404)

- **ZnS** 
    
    S. Ozaki and S. Adachi. Optical constants of cubic ZnS [doi](https://doi.org/10.1143/JJAP.32.5008)

    **COMMENTS: "Fit of author's experimental data to a simplified model of the interband transitions (MDF). Room Temperature."**

- **ZnSe** 

    M. R. Querry. Optical constants of minerals and other materials from the millimeter to the ultraviolet [url](https://api.semanticscholar.org/CorpusID:92855735)

- **ZrO2** 

    D. L Wood and K. Nassau. Refractive index of cubic zirconia stabilized with yttria [doi](https://doi.org/10.1364/AO.21.002978)

    **COMMENTS: "Cubic zirconiza; 25  °C; Y2O3 content: 12.0 mol %"**
  

## Data sets named by author and year

Metals, silicon in the visible, glasses, water, sapphire, perovskites and low-loss films of SiO2 and Ta2O5 are only here. Every entry gives the original paper, the
range of wavelengths, the file in the database of refractiveindex.info with its licence, and the sample.

<!-- begin: written by tools/build_database_info.py -->

- **Ag_Jiang2016**

    Y. Jiang, S. Pillai, M. A. Green. Realistic silver optical constants for plasmonics. Sci. Rep. 6, 30605 (2016) (See supplementary materials) [doi](https://doi.org/10.1038/srep30605)

    0.3 to 2 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Ag/nk/Jiang.yml), CC0-1.0

    **COMMENTS: "Improved dataset representative of overlayer-protected, freshly deposited and annealed Ag films on silicon-nitride and glass. Room temperature."**

- **Ag_JohnsonChristy1972**

    P. B. Johnson and R. W. Christy. Optical constants of the noble metals. Phys. Rev. B 6, 4370-4379 (1972) [doi](https://doi.org/10.1103/PhysRevB.6.4370)

    0.1879 to 1.937 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Ag/nk/Johnson.yml), CC0-1.0

    **COMMENTS: "Room temperature"**

- **Al_McPeak2015**

    K. M. McPeak, S. V. Jayanti, S. J. P. Kress, S. Meyer, S. Iotti, A. Rossinelli, D. J. Norris. Plasmonic films can easily be better: Rules and recipes. ACS Photonics 2, 326-333 (2015) [doi](https://doi.org/10.1021/ph5004237)

    0.15 to 1.7 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Al/nk/McPeak.yml), CC0-1.0

    **COMMENTS: "Thermally evaporated Al at 150 Å/s, template stripped from Si wafer"**

- **aSi_Pierce1972**

    1) D. T. Pierce and W. E. Spicer. Electronic structure of amorphous Si from photoemission and optical studies. Phys. Rev. B 5, 3017-3029 (1972) 2) Handbook of Optical Constants of Solids, Edward D. Palik, ed. Academic Press, Boston, 1985 * Ref. 2 provides numerical values for the graphical data reported in Ref. 1 [doi](https://doi.org/10.1103/PhysRevB.5.3017)

    0.1033 to 2.066 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Si/nk/Pierce.yml), CC0-1.0

    **COMMENTS: "Amorphous silicon (α-Si or a-Si). 60-nm film."**

- **Au_JohnsonChristy1972**

    P. B. Johnson and R. W. Christy. Optical constants of the noble metals. Phys. Rev. B 6, 4370-4379 (1972) [doi](https://doi.org/10.1103/PhysRevB.6.4370)

    0.1879 to 1.937 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Au/nk/Johnson.yml), CC0-1.0

    **COMMENTS: "Room temperature"**

- **Au_Olmon2012_evap**

    R. L. Olmon, B. Slovick, T. W. Johnson, D. Shelton, S.-H. Oh, G. D. Boreman, M. B. Raschke. Optical dielectric function of gold. Phys. Rev. B 86, 235147 (2012) (See Supplemental Material) [doi](https://doi.org/10.1103/PhysRevB.86.235147)

    0.3 to 24.93 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Au/nk/Olmon-ev.yml), CC0-1.0

    **COMMENTS: "Evaporated gold"**

- **Cr_JohnsonChristy1974**

    P. B. Johnson and R. W. Christy. Optical constants of transition metals: Ti, V, Cr, Mn, Fe, Co, Ni, and Pd. Phys. Rev. B 9, 5056-5070 (1974) [doi](https://doi.org/10.1103/PhysRevB.9.5056)

    0.188 to 1.937 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Cr/nk/Johnson.yml), CC0-1.0

    **COMMENTS: "Room temperature"**

- **Cu_McPeak2015**

    K. M. McPeak, S. V. Jayanti, S. J. P. Kress, S. Meyer, S. Iotti, A. Rossinelli, D. J. Norris. Plasmonic films can easily be better: Rules and recipes. ACS Photonics 2, 326-333 (2015) [doi](https://doi.org/10.1021/ph5004237)

    0.3 to 1.7 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Cu/nk/McPeak.yml), CC0-1.0

    **COMMENTS: "Thermally evaporated Cu at 35 Å/s with base pressure of 3e-8 Torr, template stripped from Si wafer"**

- **Ge_Nunley2016**

    T. N. Nunley, N. S. Fernando, N. Samarasingha, J. M. Moya, C. M. Nelson, A. A. Medina, S. Zollner. Optical constants of germanium and thermally grown germanium dioxide from 0.5 to 6.6 eV via a multi-sample ellipsometry investigation. J. Vac. Sci. Technol. B 34, 061205 (2016) (See supplemental materials) [doi](https://doi.org/10.1116/1.4963075)

    0.1879 to 2.48 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Ge/nk/Nunley.yml), CC0-1.0

    **COMMENTS: "300 K"**

- **H2O_Hale1973**

    G. M. Hale and M. R. Querry. Optical constants of water in the 200-nm to 200-µm wavelength region. Appl. Opt. 12, 555-563 (1973) See also Segelstein 1981 for more recent data from the same group. [doi](https://doi.org/10.1364/AO.12.000555)

    0.2 to 200 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/H2O/nk/Hale.yml), CC0-1.0

    **COMMENTS: "Liquid water (H2O) at 25 °C"**

- **HfO2_evap_Franta2015**

    D. Franta, D. Nečas, I. Ohlídal. Universal dispersion model for characterization of optical thin films over wide spectral range: Application to hafnia. Appl. Opt. 54, 9108–9119 (2015) (Numerical data kindly provided by Daniel Franta) [doi](https://doi.org/10.1364/AO.54.009108)

    0.114773 to 125.124 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/HfO2/nk/Franta.yml), CC0-1.0

    **COMMENTS: "Film HfO2; Deposited by e-beam evaporation on c-Si; 112.7 nm thick film with an amorphous (very fine polycrystalline) structure; Heterogenous data processing combining ellipsometric and spectrophotometric measurements; Room temperature."**

- **ITO_Moerland2016**

    R. J. Moerland and J. P. Hoogenboom. Subnanometer-accuracy optical distance ruler based on fluorescence quenching by transparent conductors. Optica 3, 112-117 (2016) (See Supplementary materials. Numerical data kindly provided by Robert Moerland) [doi](https://doi.org/10.1364/OPTICA.3.000112)

    0.401048 to 0.999961 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/other/mixed crystals/In2O3-SnO2/nk/Moerland.yml), CC0-1.0

    **COMMENTS: "17 nm ITO film on D263M glass substrate. Purchased from Optics Balzers. Surface roughness (1 sigma) = 0.4 nm. Variable angle spectroscopic ellipsometry data + normal-incidence transmittance data fitted over the 400 to 900 nm range."**

- **MAPbI3_Ball2015**

    J. M. Ball, S. D. Stranks, M. T. Hörantner, S. Hüttner, W. Zhang, E. J. W. Crossland, I. Ramirez, M. Riede, M. B. Johnston, R. H. Friend, H. J. Snaith. Optical properties and limiting photocurrent of thin-film perovskite solar cells. Energy Environ. Sci 8, 602-609 (2015) (See Supplementary materials) [doi](https://doi.org/10.1039/C4EE03224A)

    0.301 to 0.899 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/other/perovskite/CH3NH3PbI3/nk/Ball.yml), CC0-1.0

- **MAPbI3_Leguy2015**

    A. M. A. Leguy, Y. Hu, M. Campoy-Quiles, M. I. Alonso, O. J. Weber, P. Azarhoosh, M. van Schilfgaarde, M. T. Weller, T Bein, J. Nelson, P. Docampo, P. R. F. Barnes. Reversible hydration of CH3NH3PbI3 in films, single crystals, and solar cells. Chem. Matter. 27, 3397-3407 (2015) [doi](https://doi.org/10.1021/acs.chemmater.5b00660)

    0.249 to 0.789 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/other/perovskite/CH3NH3PbI3/nk/Leguy.yml), CC0-1.0

    **COMMENTS: "Single crystal CH3NH3PbI3; orientation unknown; room temperature; critical point model used for fit, 249 nm - 789 nm - fit not reliable for sub-bandgap region - see reference"**

- **MAPbI3_Phillips2015**

    L. J. Phillips, A. M. Rashed, R. E. Treharne, J. Kay, P. Yates, I. Mitrovic, A. Weerakkody, S. Hall, K. Durose. Dispersion relation data for methylammonium lead triiodide perovskite deposited on a (100) silicon wafer using a two-step vapour-phase reaction process. Data in Brief 5, 926-928 (2015) [doi](https://doi.org/10.1016/j.dib.2015.10.026)

    0.30001 to 1.50132 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/other/perovskite/CH3NH3PbI3/nk/Phillips.yml), CC0-1.0

    **COMMENTS: "A MAPI film was deposited onto a silicon wafer using a two-step vapour reaction phase process and a variable-angle ellipsometer used to take amplitude and phase change measurements. The refractive index and extinction coefficient was extracted from a multi-oscillator model fit to the ellipsometry data, as a function of wavelength, from 300 to 1500 nm"**

- **MgF2_Dodge1984_e**

    M. J. Dodge. Refractive properties of magnesium fluoride. Appl. Opt. 23, 1980-1985 (1984) [doi](https://doi.org/10.1364/AO.23.001980)

    0.2 to 7 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/MgF2/nk/Dodge-e.yml), CC0-1.0

    **COMMENTS: "19 °C. Extraordinary ray (e)."**

- **MgF2_Dodge1984_o**

    M. J. Dodge. Refractive properties of magnesium fluoride. Appl. Opt. 23, 1980-1985 (1984) [doi](https://doi.org/10.1364/AO.23.001980)

    0.2 to 7 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/MgF2/nk/Dodge-o.yml), CC0-1.0

    **COMMENTS: "19 °C. Ordinary ray (o)."**

- **MoO3_Stelling2017**

    C. Stelling, C. R. Singh, M. Karg, T. A. F. König, M. Thelakkat, M. Retsch. Plasmonic nanomeshes: their ambivalent role as transparent electrodes in organic solar cells. Sci. Rep. 7, 42530 (2017) - see Supplementary materials (Numerical data kindly provided by Tobias König) [doi](https://doi.org/10.1038/srep42530)

    0.30082 to 0.89945 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/MoO3/nk/Stelling.yml), CC0-1.0

    **COMMENTS: "Isotropic MoO3> film."**

- **Nb2O5_sputter_Lemarchand2013**

    F. Lemarchand, private communications (2013). Measurement method described in: L. Gao, F. Lemarchand, M. Lequime. Exploitation of multiple incidences spectrometric measurements for thin film reverse engineering. Opt. Express 20, 15734-15751 (2012) [doi](https://doi.org/10.1364/OE.20.015734)

    0.25 to 2.5 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Nb2O5/nk/Lemarchand.yml), CC0-1.0

    **COMMENTS: "500-nm monolayer deposited on BK7 substrate using the magnetron sputtering technique."**

- **NBK7_Schott**

    SCHOTT Zemax catalog 2017-01-20b (obtained from http://www.schott.com) See also SCHOTT glass data sheets

    0.3 to 2.5 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/specs/schott/optical/N-BK7.yml), CC0-1.0

    **COMMENTS: "step 0.5 available"**

- **P3HTPCBM_Stelling2017**

    C. Stelling, C. R. Singh, M. Karg, T. A. F. König, M. Thelakkat, M. Retsch. Plasmonic nanomeshes: their ambivalent role as transparent electrodes in organic solar cells. Sci. Rep. 7, 42530 (2017) (See Supplementary information. Numerical data kindly provided by Tobias König) [doi](https://doi.org/10.1038/srep42530)

    0.24718 to 1.68492 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/other/mixed organic/P3HT-PC61BM/nk/Stelling.yml), CC0-1.0

    **COMMENTS: "Isotropic P3HT:PC61BM thin film (thickness 80 nm) on silicon substrate."**

- **Sapphire_Malitson1972_e**

    1) I. H. Malitson and M. J. Dodge. Refractive index and birefringence of synthetic sapphire. J. Opt. Soc. Am. 62, 1405 (1972) 2) M. J. Dodge. "Refractive index" in Handbook of Laser Science and Technology, Volume IV, Optical Materials: Part 2, CRC Press, Boca Raton, 1986, p. 30 * Ref. 1 is a talk abstract in a conference program; Ref. 2 provides a dispersion formula

    0.2 to 5 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Al2O3/nk/Malitson-e.yml), CC0-1.0

    **COMMENTS: "Synthetic sapphire, Extraordinary ray (e), 20 °C"**

- **Sapphire_Malitson1972_o**

    1) I. H. Malitson and M. J. Dodge. Refractive index and birefringence of synthetic sapphire. J. Opt. Soc. Am. 62, 1405 (1972) 2) M. J. Dodge. "Refractive index" in Handbook of Laser Science and Technology, Volume IV, Optical Materials: Part 2, CRC Press, Boca Raton, 1986, p. 30 * Ref. 1 is a talk abstract in a conference program; Ref. 2 provides a dispersion formula

    0.2 to 5 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Al2O3/nk/Malitson-o.yml), CC0-1.0

    **COMMENTS: "Synthetic sapphire, Ordinary ray (o), 20 °C"**

- **Si3N4_Luke2015**

    K. Luke, Y. Okawachi, M. R. E. Lamont, A. L. Gaeta, M. Lipson. Broadband mid-infrared frequency comb generation in a Si3N4 microresonator. Opt. Lett. 40, 4823-4826 (2015) [doi](https://doi.org/10.1364/OL.40.004823)

    0.31 to 5.504 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Si3N4/nk/Luke.yml), CC0-1.0

    **COMMENTS: "340 nm Si3N4 on 3.1 μm of thermal SiO2 on silicon."**

- **Si_Green2008**

    M. A. Green. Self-consistent optical parameters of intrinsic silicon at 300K including temperature coefficients. Sol. Energ. Mat. Sol. Cells 92, 1305–1310 (2008) [doi](https://doi.org/10.1016/j.solmat.2008.06.009)

    0.25 to 1.45 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Si/nk/Green-2008.yml), CC0-1.0

    **COMMENTS: "Combination of data sets enforcing KK consistency. 300 K (27 °C). k is for band-to-band absorption."**

- **Si_Schinke2015**

    1) C. Schinke, P. C. Peest, J. Schmidt, R. Brendel, K. Bothe, M. R. Vogt, I. Kröger, S. Winter, A. Schirmacher, S. Lim, H. T. Nguyen, D. MacDonald. Uncertainty analysis for the coefficient of band-to-band absorption of crystalline silicon. AIP Advances 5, 67168 (2015) 2) M. R. Vogt. Development of physical models for the simulation of optical properties of solar cell modules. PhD. Thesis (2015) [doi](https://doi.org/10.1063%2F1.4923379)

    0.25 to 1.45 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Si/nk/Schinke.yml), CC0-1.0

    **COMMENTS: "Relative uncertainties of the absorption coefficient: 0.4% at 0.250 µm, 11% at 0.6 µm, 1.4% at 1 µm, 12% at 1.2 µm and 180% at 1.45 µm. Temperature: 295 K."**

- **SiN_PECVD_Vogt2015**

    M. R. Vogt. Development of physical models for the simulation of optical properties of solar cell modules, PhD. Thesis (2015)

    0.25 to 1.7 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Si3N4/nk/Vogt-1.yml), CC0-1.0

    **COMMENTS: "105 nm thick silicon-nitride (SiN) film on a polished Si wafer. n = 1.91 @ 633 nm. Room temperature."**

- **SiO2_IBAD_Gao2013**

    L. Gao, F. Lemarchand, M. Lequime. Refractive index determination of SiO2 layer in the UV/Vis/NIR range: spectrophotometric reverse engineering on single and bi-layer designs. J. Europ. Opt. Soc. Rap. Public. 8, 13010 (2013) (Numerical data kindly provided by F. Lemarchand) [doi](https://doi.org/10.2971/jeos.2013.13010)

    0.252 to 1.25 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/SiO2/nk/Gao.yml), CC0-1.0

    **COMMENTS: "300-nm monolayer deposited on fused silica using the ion assistance electronic beam deposition technique."**

- **SiO2_Malitson1965**

    1) I. H. Malitson. Interspecimen comparison of the refractive index of fused silica. J. Opt. Soc. Am. 55, 1205-1208 (1965) 2) C. Z. Tan. Determination of refractive index of silica glass for infrared wavelengths by IR spectroscopy. J. Non-Cryst. Solids 223, 158-163 (1998) * Sellmeier formula is reported in Ref. 1 for the 0.21–3.71 μm wavelength range. Ref. 2 verifies the validity of the formula up [doi](https://doi.org/10.1364/JOSA.55.001205)

    0.21 to 6.7 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/SiO2/nk/Malitson.yml), CC0-1.0

    **COMMENTS: "Fused silica, 20 °C"**

- **SiO2_sputter_Lemarchand2013**

    F. Lemarchand. private communications (2013). Measurement method described in: L. Gao, F. Lemarchand, M. Lequime. Exploitation of multiple incidences spectrometric measurements for thin film reverse engineering. Opt. Express 20, 15734-15751 (2012) [doi](https://doi.org/10.1364/OE.20.015734)

    0.25 to 2.5 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/SiO2/nk/Lemarchand.yml), CC0-1.0

    **COMMENTS: "580-nm monolayer deposited on BK7 substrate using the magnetron sputtering technique."**

- **SodaLime_Rubin1985_clear**

    M. Rubin. Optical properties of soda lime silica glasses. Sol. Energy Mater. 12, 275-288 (1985) [doi](https://doi.org/10.1016/0165-1633(85)90052-8)

    0.31 to 4.6 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/glass/misc/soda-lime/nk/Rubin-clear.yml), CC0-1.0

    **COMMENTS: "Clear soda lime silica window glass"**

- **Ta2O5_evap_Franta2015**

    D. Franta, D. Nečas, I. Ohlídal, A. Giglia. Dispersion model for optical thin films applicable in wide spectral range. Proc. SPIE 9628, 96281U (2015) (Numerical data kindly provided by Daniel Franta) [doi](https://doi.org/10.1117/12.2190104)

    0.142017 to 125.124 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Ta2O5/nk/Franta-2015.yml), CC0-1.0

    **COMMENTS: "Film Ta2O5; Deposited by e-beam evaporation on c-Si; 208.4 nm thick film with an amorphous (very fine polycrystalline) structure; Heterogenous data processing combining ellipsometric and spectrophotometric measurements; Room temperature."**

- **Ta2O5_IBAD_Gao2012**

    L. Gao, F. Lemarchand, M. Lequime. Exploitation of multiple incidences spectrometric measurements for thin film reverse engineering. Opt. Express 20, 15734-15751 (2012) (Numerical data kindly provided by F. Lemarchand) [doi](https://doi.org/10.1364/OE.20.015734)

    0.35 to 1.8 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Ta2O5/nk/Gao.yml), CC0-1.0

    **COMMENTS: "400-nm monolayer deposited on 160-µm BK7 substrate using the ion assistance electronic beam deposition technique."**

- **Ti_JohnsonChristy1974**

    P. B. Johnson and R. W. Christy. Optical constants of transition metals: Ti, V, Cr, Mn, Fe, Co, Ni, and Pd. Phys. Rev. B 9, 5056-5070 (1974) [doi](https://doi.org/10.1103/PhysRevB.9.5056)

    0.188 to 1.937 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/Ti/nk/Johnson.yml), CC0-1.0

    **COMMENTS: "Room temperature"**

- **TiO2_ALD_Siefke2016**

    T. Siefke, S. Kroker, K. Pfeiffer, O. Puffky, K. Dietrich, D. Franta, I. Ohlídal, A. Szeghalmi, E.-B. Kley, A. Tünnermann. Materials pushing the application limits of wire grid polarizers further into the deep ultraviolet spectral range. Adv. Opt. Mater. 4, 1780–1786 (2016) (Numerical data kindly provided by Thomas Siefke) [doi](https://doi.org/10.1002/adom.201600250)

    0.120181 to 125.123 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/TiO2/nk/Siefke.yml), CC0-1.0

    **COMMENTS: "Film: prepared by ALD, 350 nm TiO2. See Ratzsch et al. Nanotechnology 26, 024003 (2015). Measurement: ellipsometer Jobin Yvon UVISEL2 VUV: 1.5–8.7 eV; ellipsometer Jobin Yvon UVISEL: 0.6–6.5 eV; ellipsometer Woollam IRVASE: 300–6500 cm-1; spectrophotometer McPhersom VUVas 2000: 5.6–10.3 eV; spectrophotometer Perkin Elmer Lambda 1050: 0.5-6.7 eV; spectrophotometer Bruker Vertex 80v: 80-7500 cm-1. F"**

- **ZnO_Stelling2017**

    C. Stelling, C. R. Singh, M. Karg, T. A. F. König, M. Thelakkat, M. Retsch. Plasmonic nanomeshes: their ambivalent role as transparent electrodes in organic solar cells. Sci. Rep. 7, 42530 (2017) - see Supplementary information (Numerical data kindly provided by Tobias König) [doi](https://doi.org/10.1038/srep42530)

    0.30158 to 1.68492 µm, [data file](https://github.com/polyanskiy/refractiveindex.info-database/blob/v2026-05-24/database/data/main/ZnO/nk/Stelling.yml), CC0-1.0

    **COMMENTS: "Isotropic ZnO thin film (thickness 40 nm) on silicon substrate."**

<!-- end -->
