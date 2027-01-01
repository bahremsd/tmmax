"""The file format ``stack-v1``: a stack and a sweep in YAML or JSON.

The functions here work on plain Python objects and import neither JAX nor NumPy. Values stay in the units of the file, so ``load`` after ``dump`` gives the same
object. YAML needs PyYAML (``pip install tmmax[cli]``).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "LayerSpec",
    "LinSpace",
    "StackFileError",
    "StackSpec",
    "dump_stack",
    "grids_si",
    "load_stack",
    "parse_stack",
    "stack_sha256",
    "to_make_stack_args",
    "validate_stack",
]

VERSION = 1
LENGTH = {"m": 1.0, "um": 1e-6, "nm": 1e-9}
ANGLE = {"deg": math.pi / 180, "rad": 1.0}
OUTPUTS = ("R", "T", "A")
POLARIZATIONS = ("s", "p", "u")


class StackFileError(ValueError):
    """The file does not follow the format; the message lists every problem."""


@dataclass(frozen=True)
class LinSpace:
    """``num`` equal steps from ``start`` to ``stop``, both included."""

    start: float
    stop: float
    num: int

    def values(self) -> tuple[float, ...]:
        if self.num == 1:
            return (self.start,)
        step = (self.stop - self.start) / (self.num - 1)
        return tuple(self.start + i * step for i in range(self.num - 1)) + (self.stop,)


@dataclass(frozen=True)
class LayerSpec:
    """``material`` is a name or ``(n, k)``; ``thickness`` is in the length unit of the file."""

    material: str | tuple[float, float]
    thickness: float
    incoherent: bool = False


@dataclass(frozen=True)
class StackSpec:
    """Content of a stack file in its own units."""

    incident: str | tuple[float, float]
    layers: tuple[LayerSpec, ...]
    exit: str | tuple[float, float]
    wavelength: LinSpace | tuple[float, ...]
    angle: LinSpace | tuple[float, ...] = (0.0,)
    polarization: tuple[str, ...] = ("s",)
    outputs: tuple[str, ...] = OUTPUTS
    length_unit: str = "nm"
    wavelength_unit: str = "nm"
    angle_unit: str = "deg"
    name: str = ""


class _Reader:
    """Walks through the file and collects all problems."""

    def __init__(self):
        self.problems: list[str] = []

    def bad(self, where, text):
        self.problems.append(f"{where}: {text}")

    def keys(self, data, where, allowed, required=()):
        if not isinstance(data, Mapping):
            self.bad(where, f"expected a table with keys, got {type(data).__name__}")
            return {}
        for key in data:
            if key not in allowed:
                close = difflib.get_close_matches(str(key), allowed, 1)
                self.bad(where, f"unknown key {key!r}" + (f"; did you mean {close[0]!r}?" if close else f"; allowed: {', '.join(allowed)}"))
        for key in required:
            if key not in data:
                self.bad(where, f"{key!r} is missing")
        return data

    def number(self, x, where, *, low=None):
        if isinstance(x, str):
            try:
                float(x)
            except ValueError:
                pass
            else:
                self.bad(where, f"{x!r} is text, not a number; YAML reads 1e6 as text, write 1.0e+6")
                return math.nan
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            self.bad(where, f"expected a number, got {x!r}")
            return math.nan
        if not math.isfinite(x) or (low is not None and x < low):
            self.bad(where, f"expected a finite number{f' >= {low}' if low is not None else ''}, got {x}")
        return float(x)

    def medium(self, x, where):
        if isinstance(x, str):
            if not x.strip():
                self.bad(where, "the name is empty")
            return x
        if isinstance(x, Mapping):
            d = self.keys(x, where, ("n", "k"), ("n",))
            return self.number(d.get("n", 1.0), f"{where}.n"), self.number(d.get("k", 0.0), f"{where}.k")
        if x is None:
            self.bad(where, "a material is missing")
            return 1.0, 0.0
        return self.number(x, where), 0.0

    def grid(self, x, where):
        if isinstance(x, Mapping):
            d = self.keys(x, where, ("start", "stop", "num"), ("start", "stop", "num"))
            num = d.get("num", 1)
            if isinstance(num, bool) or not isinstance(num, int) or num < 1:
                self.bad(f"{where}.num", f"expected a whole number >= 1, got {num!r}")
                num = 1
            return LinSpace(self.number(d.get("start", 1.0), f"{where}.start"), self.number(d.get("stop", 1.0), f"{where}.stop"), num)
        values = x if isinstance(x, (list, tuple)) else [x]
        if not values:
            self.bad(where, "the list is empty")
        return tuple(self.number(v, f"{where}[{i}]") for i, v in enumerate(values))

    def choices(self, x, where, allowed):
        values = tuple(x) if isinstance(x, (list, tuple)) else (x,)
        for v in values:
            if v not in allowed:
                self.bad(where, f"{v!r} is not one of {', '.join(allowed)}")
        if not values:
            self.bad(where, "the list is empty")
        return values


def _read(data) -> tuple[StackSpec | None, list[str]]:
    r = _Reader()
    top = r.keys(
        data,
        "file",
        ("tmmax_stack", "name", "units", "incident", "layers", "exit", "sweep", "outputs"),
        ("tmmax_stack", "units", "incident", "layers", "exit", "sweep"),
    )
    if not top:
        return None, r.problems
    version = top.get("tmmax_stack", VERSION)
    if isinstance(version, int) and version > VERSION:
        return None, [f"tmmax_stack: version {version} is newer than this program ({VERSION}); upgrade tmmax"]
    if version != VERSION or isinstance(version, bool):
        r.bad("tmmax_stack", f"expected {VERSION}, got {version!r}")
    units = r.keys(top.get("units", {}), "units", ("length", "wavelength", "angle"), ("length", "wavelength", "angle")) if "units" in top else {}
    length, wave, angle = units.get("length", "nm"), units.get("wavelength", "nm"), units.get("angle", "deg")
    for where, unit, table in (("units.length", length, LENGTH), ("units.wavelength", wave, LENGTH), ("units.angle", angle, ANGLE)):
        if unit not in table:
            r.bad(where, f"{unit!r} is not one of {', '.join(table)}")
    layers = top.get("layers", [])
    if not isinstance(layers, (list, tuple)):
        r.bad("layers", "expected a list")
        layers = []
    specs = []
    for i, layer in enumerate(layers):
        where = f"layers[{i}]"
        d = r.keys(layer, where, ("material", "thickness", "incoherent"), ("material", "thickness"))
        flag = d.get("incoherent", False)
        if not isinstance(flag, bool):
            r.bad(f"{where}.incoherent", f"expected true or false, got {flag!r}")
        if d:
            specs.append(
                LayerSpec(
                    r.medium(d.get("material", "Air"), f"{where}.material"),
                    r.number(d.get("thickness", 0.0), f"{where}.thickness", low=0),
                    bool(flag),
                )
            )
    sweep = r.keys(top.get("sweep", {}), "sweep", ("wavelength", "angle", "polarization"), ("wavelength",)) if "sweep" in top else {}
    wavelength = r.grid(sweep.get("wavelength", 500.0), "sweep.wavelength")
    if any(v <= 0 for v in (wavelength.values() if isinstance(wavelength, LinSpace) else wavelength)):
        r.bad("sweep.wavelength", "wavelengths must be positive")
    spec = StackSpec(
        incident=r.medium(top.get("incident", "Air"), "incident"),
        layers=tuple(specs),
        exit=r.medium(top.get("exit", "Air"), "exit"),
        wavelength=wavelength,
        angle=r.grid(sweep.get("angle", 0.0), "sweep.angle"),
        polarization=r.choices(sweep.get("polarization", "s"), "sweep.polarization", POLARIZATIONS),
        outputs=r.choices(top.get("outputs", list(OUTPUTS)), "outputs", OUTPUTS),
        length_unit=length,
        wavelength_unit=wave,
        angle_unit=angle,
        name=str(top.get("name", "")),
    )
    return spec, r.problems


def validate_stack(data: Mapping) -> list[str]:
    """All problems as ``"layers[1].thickness: ..."``; an empty list means that the file is fine."""
    return _read(data)[1]


def parse_stack(data: Mapping) -> StackSpec:
    """Turn the content of a file into a ``StackSpec``; raises ``StackFileError`` with all problems."""
    spec, problems = _read(data)
    if problems:
        raise StackFileError("\n".join(problems))
    return spec  # type: ignore[return-value]


def _yaml():
    try:
        import yaml
    except ImportError:
        raise ImportError("YAML files need PyYAML: pip install 'tmmax[cli]'; JSON works without it") from None
    return yaml


def read_data(path) -> Any:
    """Content of a ``.json``, ``.yaml`` or ``.yml`` file as plain objects."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise StackFileError(f"{path}: {error}") from None
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise StackFileError(f"{path}: expected .yaml, .yml or .json")
    yaml = _yaml()
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise StackFileError(f"{path}: {error}") from None


def load_stack(path: str | os.PathLike) -> StackSpec:
    """Read a ``.json``, ``.yaml`` or ``.yml`` file."""
    return parse_stack(read_data(path))


def _plain(spec: StackSpec) -> dict:
    medium = lambda m: m if isinstance(m, str) else (m[0] if m[1] == 0 else {"n": m[0], "k": m[1]})
    grid = lambda g: {"start": g.start, "stop": g.stop, "num": g.num} if isinstance(g, LinSpace) else list(g)
    layers = [{"material": medium(x.material), "thickness": x.thickness, **({"incoherent": True} if x.incoherent else {})} for x in spec.layers]
    return {
        "tmmax_stack": VERSION,
        **({"name": spec.name} if spec.name else {}),
        "units": {"length": spec.length_unit, "wavelength": spec.wavelength_unit, "angle": spec.angle_unit},
        "incident": medium(spec.incident),
        "layers": layers,
        "exit": medium(spec.exit),
        "sweep": {"wavelength": grid(spec.wavelength), "angle": grid(spec.angle), "polarization": list(spec.polarization)},
        "outputs": list(spec.outputs),
    }


def dump_stack(spec: StackSpec, path=None, *, fmt: str | None = None) -> str:
    """Text of the file; with ``path`` also written there. ``fmt`` is ``"json"`` or ``"yaml"`` and follows the name of the file by default."""
    fmt = fmt or ("json" if path is None or str(path).lower().endswith(".json") else "yaml")
    if fmt not in ("json", "yaml"):
        raise ValueError(f"fmt must be 'json' or 'yaml', got {fmt!r}")
    text = json.dumps(_plain(spec), indent=2) + "\n" if fmt == "json" else _yaml().safe_dump(_plain(spec), sort_keys=False)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8", newline="\n")
    return text


def stack_sha256(path) -> str:
    """Checksum of the file, for the record next to a result."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_make_stack_args(spec: StackSpec) -> dict:
    """Keyword arguments of :func:`tmmax.make_stack`, in metres."""
    medium = lambda m: m if isinstance(m, str) else complex(*m) if m[1] else m[0]
    scale = LENGTH[spec.length_unit]
    args = {
        "layers": [medium(spec.incident), *(medium(x.material) for x in spec.layers), medium(spec.exit)],
        "thickness": [x.thickness * scale for x in spec.layers],
    }
    if any(x.incoherent for x in spec.layers):
        args["incoherent"] = [x.incoherent for x in spec.layers]
    return args


def grids_si(spec: StackSpec) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Wavelengths in metres and angles in radians."""
    values = lambda g: g.values() if isinstance(g, LinSpace) else g
    return tuple(v * LENGTH[spec.wavelength_unit] for v in values(spec.wavelength)), tuple(v * ANGLE[spec.angle_unit] for v in values(spec.angle))
