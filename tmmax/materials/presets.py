"""Ready-made dispersion models with their sources (no files are read)."""

from __future__ import annotations

import jax.numpy as jnp

from .models import Sellmeier
from .types import MaterialMeta

__all__ = ["bk7_schott", "fused_silica_malitson1965"]


def fused_silica_malitson1965() -> Sellmeier:
    """Fused silica at 20 C, 0.21 to 6.7 µm. I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965)."""
    return Sellmeier(
        b=jnp.asarray([0.6961663, 0.4079426, 0.8974794]),
        c_um2=jnp.asarray([0.0684043**2, 0.1162414**2, 9.896161**2]),
        meta=MaterialMeta(
            "SiO2_FusedSilica_Malitson1965",
            "I. H. Malitson, Interspecimen comparison of the refractive index of fused silica, J. Opt. Soc. Am. 55, 1205-1208 (1965)",
            "https://doi.org/10.1364/JOSA.55.001205",
            "Sellmeier formula",
            0.21e-6,
            6.7e-6,
            293.15,
        ),
    )


def bk7_schott() -> Sellmeier:
    """SCHOTT N-BK7 glass, 0.3 to 2.5 µm (SCHOTT optical glass data sheet)."""
    return Sellmeier(
        b=jnp.asarray([1.03961212, 0.231792344, 1.01046945]),
        c_um2=jnp.asarray([0.00600069867, 0.0200179144, 103.560653]),
        meta=MaterialMeta(
            "N-BK7_SCHOTT",
            "SCHOTT Zemax catalog 2017-01-20b, N-BK7 (via refractiveindex.info)",
            "",
            "Sellmeier formula",
            0.3e-6,
            2.5e-6,
            293.15,
        ),
    )
