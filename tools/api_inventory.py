"""Public-API inventory and snapshot tool (TEST-02).

Two pure functions do the work and a thin command-line edge reads and writes files:

    collect(modules)          live signatures -> dict
    compare(old, new)         two dicts -> list of problems (empty means ok)

The snapshot in ``tests/api/public_api_v1.json`` is written once by hand with
``--write``; tests only read it.  ``--check`` compares the live tree against the
snapshot and runs no R/T numerics, so it is cheap and safe in CI.

This module is a developer edge tool: it is the only place that touches the
filesystem.  ``collect`` imports the legacy modules and reads signatures; it does
not call any numerical function.
"""

from __future__ import annotations

import importlib
import inspect
import json
import sys
from pathlib import Path

# Allow ``python tools/api_inventory.py`` from the repo root without installing.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

MODULES = (
    "tmmax.tmm",
    "tmmax.angle",
    "tmmax.wavevector",
    "tmmax.fresnel",
    "tmmax.reflect_transmit",
    "tmmax.cascaded_matmul",
    "tmmax.data",
    "tmmax.analysis",
    "tmmax.plots",
    "tmmax.compat.tmm",
)

# Public attributes frozen by presence (values are not frozen, except ``EPSILON``
# whose value is checked by the tests).  Public names loaded lazily through the
# PEP 562 table in ``tmmax/__init__.py`` are listed here by presence too.
ATTRIBUTES = {
    "tmmax": ["__version__", "description", "nk_data_dir", "show_versions"],
    "tmmax.angle": ["EPSILON"],
    "tmmax.data": ["nk_data_dir"],
    "tmmax.compat.tmm": ["ByrnesResult"],
}

BASELINE = "dc4b904"


def _is_plain_literal(value) -> bool:
    """True for a default whose ``repr`` is stable across Python/JAX versions."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, tuple):
        return all(_is_plain_literal(item) for item in value)
    return False


def _params(signature) -> list[dict]:
    params = []
    for parameter in signature.parameters.values():
        if parameter.default is inspect._empty:
            default = None
        else:
            if not _is_plain_literal(parameter.default):
                raise ValueError(f"non-literal default for parameter {parameter.name!r}: {parameter.default!r}")
            default = repr(parameter.default)
            if " at 0x" in default:
                raise ValueError(f"default repr contains a memory address for parameter {parameter.name!r}: {default!r}")
        params.append({"name": parameter.name, "kind": parameter.kind.name, "default": default})
    return params


def _unwrapped_module(obj) -> str:
    try:
        return str(getattr(inspect.unwrap(obj), "__module__", ""))
    except Exception:
        return ""


def collect(modules: tuple[str, ...] = MODULES) -> dict:
    """Return the live public surface of ``modules`` as plain dicts.

    A public name is any callable in ``vars(module)`` without a leading
    underscore whose unwrapped ``__module__`` starts with ``tmmax``.  This keeps
    re-exports and drops imported helpers such as ``jnp`` and ``vmap``.
    """
    snapshot: dict = {"modules": {}, "attributes": {}}
    for module_name in modules:
        module = importlib.import_module(module_name)
        names: dict = {}
        for name, obj in vars(module).items():
            if name.startswith("_"):
                continue
            try:
                unwrapped = inspect.unwrap(obj)
            except Exception:
                continue
            if not callable(unwrapped):
                continue
            if not _unwrapped_module(obj).startswith("tmmax"):
                continue
            try:
                signature = inspect.signature(obj)
            except (ValueError, TypeError):
                continue
            names[name] = {
                "defined_in": unwrapped.__module__,
                "params": _params(signature),
            }
        snapshot["modules"][module_name] = names

    for module_name, names in ATTRIBUTES.items():
        module = importlib.import_module(module_name)
        missing = [name for name in names if not hasattr(module, name)]
        if missing:
            raise AttributeError(f"{module_name} is missing public attributes: {missing}")
        snapshot["attributes"][module_name] = list(names)
    return snapshot


def compare(old: dict, new: dict) -> list[str]:
    """Return a list of backward-compatibility problems; empty means ok.

    A change of ``defined_in`` is *not* a problem: a definition may move while the
    name still imports from the same public module (needed by INFRA-04).  Removal,
    rename, a changed parameter name/kind/default, a reorder, or a new positional
    or default-less parameter are problems.
    """
    problems: list[str] = []
    for module_name, old_names in old.get("modules", {}).items():
        new_names = new.get("modules", {}).get(module_name, {})
        for name, old_entry in old_names.items():
            old_params = old_entry["params"]
            new_entry = new_names.get(name)
            if new_entry is None:
                problems.append(f"{module_name}.{name}: removed or not importable (old params={old_params}, new params=None)")
                continue
            new_params = new_entry["params"]
            if new_params[: len(old_params)] != old_params:
                problems.append(f"{module_name}.{name}: params changed (old params={old_params}, new params={new_params})")
            for extra in new_params[len(old_params) :]:
                if extra["kind"] != "KEYWORD_ONLY" or extra["default"] is None:
                    problems.append(
                        f"{module_name}.{name}: new param {extra['name']!r} must be "
                        f"keyword-only with a default "
                        f"(old params={old_params}, new params={new_params})"
                    )
    for module_name, names in old.get("attributes", {}).items():
        new_names = new.get("attributes", {}).get(module_name, [])
        for name in names:
            if name not in new_names:
                problems.append(f"{module_name}.{name}: public attribute removed")
    return problems


def _return_record(result) -> dict:
    """Describe the (R, T) container of a real call (type check, not numerics)."""
    container = "tuple" if type(result) is tuple else type(result).__name__
    first = result[0]
    return {
        "container": container,
        "len": len(result),
        "shape": f"({first.shape[0]}, {first.shape[1]})",
        "dtype": str(first.dtype),
    }


def collect_returns() -> dict:
    """Run a tiny (R, T) call per entry point and record the container contract.

    Called only from ``--write``.  The probes use three angles and two
    wavelengths so the recorded shape ``(3, 2)`` catches a transposed result.
    """
    import jax.numpy as jnp

    from tmmax.data import create_data, material_distribution_to_set
    from tmmax.tmm import tmm, tmm_coh, vectorized_coh_tmm

    material_list = ["Air", "SiO2", "Air"]
    thickness_list = jnp.array([100e-9])
    wavelength_arr = jnp.array([500e-9, 600e-9])
    angle_of_incidences = jnp.array([0.0, 0.3, 0.6])

    material_set, material_distribution = material_distribution_to_set(material_list)
    data = create_data(material_set)

    return {
        "tmmax.tmm.tmm": _return_record(tmm(material_list, thickness_list, wavelength_arr, angle_of_incidences)),
        "tmmax.tmm.tmm_coh": _return_record(tmm_coh(material_list, thickness_list, wavelength_arr, angle_of_incidences, "s")),
        "tmmax.tmm.vectorized_coh_tmm": _return_record(
            vectorized_coh_tmm(
                data,
                material_distribution,
                thickness_list,
                wavelength_arr,
                angle_of_incidences,
                jnp.array([False]),
            )
        ),
    }


def collect_errors() -> dict:
    """Record the exact ``(exception type, message)`` pairs raised by ``tmm``.

    Called only from ``--write``.  Every probe fails input validation before any
    R/T numerics run.
    """
    import jax.numpy as jnp

    from tmmax.tmm import tmm

    good_material = ["Air", "SiO2", "Air"]
    good_thickness = jnp.array([100e-9])
    good_wavelength = jnp.array([500e-9])
    good_angle = jnp.array([0.0])

    probes = [
        lambda: tmm(
            material_list="SiO2",
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=[],
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=["Air", 42, "Air"],
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=[100e-9],
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=jnp.array([100e-9, 200e-9]),
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=jnp.array([-100e-9]),
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=[500e-9],
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=jnp.array([0.0]),
            angle_of_incidences=good_angle,
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=[0.0],
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=jnp.array([-1.0]),
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
            coherency_list=[1],
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
            coherency_list=jnp.array([1, 0]),
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
            coherency_list=jnp.array([2]),
        ),
        lambda: tmm(
            material_list=good_material,
            thickness_list=good_thickness,
            wavelength_arr=good_wavelength,
            angle_of_incidences=good_angle,
            polarization="x",
        ),
    ]

    errors = []
    for probe in probes:
        try:
            probe()
        except Exception as exc:  # noqa: BLE001 - the probe is expected to raise
            errors.append([type(exc).__name__, str(exc)])
        else:
            raise AssertionError("an error probe did not raise")
    return {"tmmax.tmm.tmm": errors}


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _dump(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, sort_keys=True)
        handle.write("\n")


def _cmd_write(path: str) -> int:
    import os

    if os.path.exists(path):
        print(f"refusing to overwrite existing snapshot: {path}", file=sys.stderr)
        return 1
    snapshot = collect()
    snapshot.update(
        {
            "schema": 1,
            "baseline": BASELINE,
            "returns": collect_returns(),
            "errors": collect_errors(),
            "planned_relaxations": [],
        }
    )
    _dump(path, snapshot)
    print(f"wrote {path}")
    return 0


def _cmd_check(path: str) -> int:
    old = _load(path)
    new = collect()
    problems = compare(old, new)
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} API problem(s)", file=sys.stderr)
        return 1
    print("API snapshot OK")
    return 0


def _cmd_append_new(path: str) -> int:
    old = _load(path)
    new = collect()
    added: list[str] = []
    for module_name, names in new["modules"].items():
        old_names = old.setdefault("modules", {}).setdefault(module_name, {})
        for name, entry in names.items():
            if name not in old_names:
                old_names[name] = entry
                added.append(f"{module_name}.{name}")
    for module_name, names in new["attributes"].items():
        old_names = old.setdefault("attributes", {}).setdefault(module_name, [])
        for name in names:
            if name not in old_names:
                old_names.append(name)
                added.append(f"{module_name}.{name} (attribute)")
    if added:
        _dump(path, old)
    print("appended: " + (", ".join(added) if added else "(nothing new)"))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(
            "usage: python tools/api_inventory.py {--write|--check|--append-new} PATH",
            file=sys.stderr,
        )
        return 2
    mode, path = argv
    if mode == "--write":
        return _cmd_write(path)
    if mode == "--check":
        return _cmd_check(path)
    if mode == "--append-new":
        return _cmd_append_new(path)
    print(f"unknown mode {mode!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
