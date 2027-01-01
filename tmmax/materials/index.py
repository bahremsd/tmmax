"""What is known about a material, and pure queries over many of them."""

from __future__ import annotations

import difflib
from typing import NamedTuple

__all__ = ["MaterialInfo", "filter_infos", "suggest_names"]


class MaterialInfo(NamedTuple):
    """One line of the material catalogue. ``wl_min_m`` is ``None`` when the range is not known without a download."""

    name: str
    library: str  # "builtin", "user" or "rii"
    source: str = ""
    doi: str = ""
    method: str = ""
    license: str = ""
    tag: str = ""
    wl_min_m: float | None = None
    wl_max_m: float | None = None
    temperature_K: float | None = None
    flags: tuple[str, ...] = ()
    advisories: tuple[str, ...] = ()  # sentences
    tags: tuple[str, ...] = ()

    def __repr__(self) -> str:
        span = "unknown" if self.wl_min_m is None else f"{self.wl_min_m * 1e6:.4g} to {self.wl_max_m * 1e6:.4g} µm"  # type: ignore[operator]
        rows = [
            ("library", self.library + (f" ({self.tag})" if self.tag else "")),
            ("range", span),
            ("source", self.source),
            ("doi", self.doi),
            ("sample", self.method),
            ("temperature", "" if self.temperature_K is None else f"{self.temperature_K:g} K"),
            ("licence", self.license),
            ("flags", ", ".join(self.flags)),
            *(("warning", a) for a in self.advisories),
        ]
        return "\n".join([self.name, *(f"  {k:<12}{v}" for k, v in rows if v)])


def filter_infos(infos, *, query: str | None = None, covers_wavelength_m=None, library: str = "all") -> tuple[MaterialInfo, ...]:
    """Every word of ``query`` must occur in the name, the source, the sample description or the tags. Sorted by name."""
    words = (query or "").casefold().split()
    points = (
        []
        if covers_wavelength_m is None
        else [float(w) for w in (covers_wavelength_m if hasattr(covers_wavelength_m, "__len__") else [covers_wavelength_m])]
    )

    def keep(i: MaterialInfo) -> bool:
        text = " ".join((i.name, i.source, i.method, *i.tags)).casefold()
        covered = i.wl_min_m is not None and i.wl_max_m is not None and all(i.wl_min_m <= p <= i.wl_max_m for p in points)
        return library in ("all", i.library) and all(w in text for w in words) and (not points or covered)

    return tuple(sorted((i for i in infos if keep(i)), key=lambda i: (words != [i.name.casefold()], i.name.casefold(), i.name)))


def suggest_names(name: str, names, n: int = 3, cutoff: float = 0.4) -> tuple[str, ...]:
    """The ``n`` most similar names: first the data sets of that material (``"Au"``: ``"Au_JohnsonChristy1972"``), then similar spelling, then names
    that contain it (``"BK7"``: ``"NBK7_Schott"``)."""
    folded, short = {x.casefold(): x for x in names}, str(name).casefold()
    near = [x for x in folded if x == short] + [x for x in sorted(folded) if short and x.startswith(short + "_")]
    near += [x for x in sorted(folded) if len(short) > 1 and x.startswith(short)]
    near += difflib.get_close_matches(short, folded, n, cutoff)
    near += [x for x in sorted(folded) if len(short) > 2 and short in x]
    return tuple(folded[x] for x in list(dict.fromkeys(near))[:n])
