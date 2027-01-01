"""Public-API snapshot tests (TEST-02).

The snapshot ``public_api_v1.json`` is generated once by hand with
``python tools/api_inventory.py --write ...``; these tests only read it.  They
never import matplotlib/pandas beyond what the package already imports and never
write into the package or the repository tree.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import api_inventory
import jax
import jax.numpy as jnp
import pytest
from known_bugs import known_bug, x64_crash_condition

SNAPSHOT_PATH = Path(__file__).with_name("public_api_v1.json")
SNAPSHOT = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("module_name", api_inventory.MODULES)
def test_public_signatures(module_name):
    """Every frozen name keeps its module path, parameters and defaults."""
    old = {
        "modules": {module_name: SNAPSHOT["modules"][module_name]},
        "attributes": {},
    }
    live = api_inventory.collect((module_name,))
    assert api_inventory.compare(old, live) == []


def _check_snapshot_invariants(snapshot):
    """Assert the structural invariants every v1 snapshot must keep.

    The surface may only grow (``--append-new``), and ``planned_relaxations`` may
    gain well-formed entries when a deliberate change lands, so the counts are
    lower bounds: a hand-deleted entry still fails.
    """
    assert snapshot["schema"] == 1
    assert snapshot["baseline"] == "dc4b904"

    relaxations = snapshot["planned_relaxations"]
    assert isinstance(relaxations, list)
    for entry in relaxations:
        assert isinstance(entry, dict)
        assert {"id", "what", "changelog"} <= set(entry)

    total = sum(len(names) for names in snapshot["modules"].values())
    defined_here = sum(1 for module_name, names in snapshot["modules"].items() for entry in names.values() if entry["defined_in"] == module_name)
    # Lower bounds, so the snapshot may grow; they must equal the smallest size the
    # frozen surface may have (PERF-01 added ``tmmax.data.clear_table_cache``,
    # MAT-03 added ``tmmax.materials.range_check``), so a hand-deleted entry still
    # fails.
    assert defined_here >= 68
    assert total >= 86
    for names in snapshot["modules"].values():
        for entry in names.values():
            for parameter in entry["params"]:
                assert " at 0x" not in str(parameter["default"])


def test_snapshot_is_well_formed():
    """The snapshot lists the full frozen surface and no unstable defaults."""
    _check_snapshot_invariants(SNAPSHOT)


def test_invariant_rejects_removed_entry():
    """A hand-deleted snapshot entry fails the invariant."""
    broken = copy.deepcopy(SNAPSHOT)
    broken["modules"]["tmmax.fresnel"].pop("fresnel_p")
    with pytest.raises(AssertionError):
        _check_snapshot_invariants(broken)


def test_invariant_allows_growth_and_relaxations():
    """A well-formed relaxation and an extra name pass the invariant."""
    grown = copy.deepcopy(SNAPSHOT)
    grown["planned_relaxations"].append(
        {
            "id": "API-02",
            "what": "accept NumPy arrays and lists for the array arguments of tmm()",
            "changelog": "Changed results / Added: tmm() accepts NumPy arrays and lists",
        }
    )
    grown["modules"]["tmmax.fresnel"]["fresnel_new"] = {
        "defined_in": "tmmax.fresnel",
        "params": [{"name": "x", "kind": "POSITIONAL_OR_KEYWORD", "default": None}],
    }
    _check_snapshot_invariants(grown)


MATERIAL_LIST = ["Air", "SiO2", "Air"]
THICKNESS_LIST = jnp.array([100e-9])
WAVELENGTH_ARR = jnp.array([500e-9, 600e-9])
ANGLE_OF_INCIDENCES = jnp.array([0.0, 0.3, 0.6])

RETURN_KEYS = (
    "tmmax.tmm.tmm",
    "tmmax.tmm.tmm_coh",
    "tmmax.tmm.vectorized_coh_tmm",
)


def _call_returning(key):
    from tmmax.data import create_data, material_distribution_to_set
    from tmmax.tmm import tmm, tmm_coh, vectorized_coh_tmm

    if key == "tmmax.tmm.tmm":
        return tmm(MATERIAL_LIST, THICKNESS_LIST, WAVELENGTH_ARR, ANGLE_OF_INCIDENCES)
    if key == "tmmax.tmm.tmm_coh":
        return tmm_coh(MATERIAL_LIST, THICKNESS_LIST, WAVELENGTH_ARR, ANGLE_OF_INCIDENCES, "s")
    material_set, material_distribution = material_distribution_to_set(MATERIAL_LIST)
    return vectorized_coh_tmm(
        create_data(material_set),
        material_distribution,
        THICKNESS_LIST,
        WAVELENGTH_ARR,
        ANGLE_OF_INCIDENCES,
        jnp.array([False]),
    )


def _parse_shape(text):
    return tuple(int(part) for part in text.strip("()").split(",") if part.strip())


def _assert_container(result, record):
    assert type(result) is tuple
    assert record["container"] == "tuple"
    assert len(result) == record["len"] == 2
    expected_shape = _parse_shape(record["shape"])
    for array in result:
        assert array.shape == expected_shape
        if not jax.config.jax_enable_x64:
            assert str(array.dtype) == record["dtype"]


@pytest.mark.parametrize("key", RETURN_KEYS)
@known_bug("x64_crash", condition=x64_crash_condition())
def test_return_container(key):
    """The R/T entry points return a plain tuple of two (n_angles, n_wl) arrays."""
    _assert_container(_call_returning(key), SNAPSHOT["returns"][key])


@pytest.mark.slow
@known_bug("x64_crash", condition=x64_crash_condition())
def test_return_container_incoherent():
    """The incoherent tmm path keeps the same tuple contract."""
    from tmmax.tmm import tmm

    result = tmm(
        MATERIAL_LIST,
        THICKNESS_LIST,
        WAVELENGTH_ARR,
        ANGLE_OF_INCIDENCES,
        coherency_list=jnp.array([1]),
    )
    _assert_container(result, SNAPSHOT["returns"]["tmmax.tmm.tmm"])


def _tmm_error_probes():
    from tmmax.tmm import tmm

    good_material = ["Air", "SiO2", "Air"]
    good_thickness = jnp.array([100e-9])
    good_wavelength = jnp.array([500e-9])
    good_angle = jnp.array([0.0])
    return [
        lambda: tmm("SiO2", good_thickness, good_wavelength, good_angle),
        lambda: tmm([], good_thickness, good_wavelength, good_angle),
        lambda: tmm(["Air", 42, "Air"], good_thickness, good_wavelength, good_angle),
        lambda: tmm(good_material, (100e-9,), good_wavelength, good_angle),
        lambda: tmm(good_material, jnp.array([100e-9, 200e-9]), good_wavelength, good_angle),
        lambda: tmm(good_material, jnp.array([-100e-9]), good_wavelength, good_angle),
        lambda: tmm(good_material, good_thickness, (500e-9,), good_angle),
        lambda: tmm(good_material, good_thickness, jnp.array([0.0]), good_angle),
        lambda: tmm(good_material, good_thickness, good_wavelength, (0.0,)),
        lambda: tmm(good_material, good_thickness, good_wavelength, jnp.array([-1.0])),
        lambda: tmm(
            good_material,
            good_thickness,
            good_wavelength,
            good_angle,
            coherency_list=[1],
        ),
        lambda: tmm(
            good_material,
            good_thickness,
            good_wavelength,
            good_angle,
            coherency_list=jnp.array([1, 0]),
        ),
        lambda: tmm(
            good_material,
            good_thickness,
            good_wavelength,
            good_angle,
            coherency_list=jnp.array([2]),
        ),
        lambda: tmm(
            good_material,
            good_thickness,
            good_wavelength,
            good_angle,
            polarization="x",
        ),
    ]


@pytest.mark.parametrize("index", range(len(SNAPSHOT["errors"]["tmmax.tmm.tmm"])))
def test_tmm_error_messages(index):
    """The 14 tmm() validation errors keep their exact type and message."""
    expected_type, expected_message = SNAPSHOT["errors"]["tmmax.tmm.tmm"][index]
    with pytest.raises(Exception) as excinfo:
        _tmm_error_probes()[index]()
    assert type(excinfo.value).__name__ == expected_type
    assert str(excinfo.value) == expected_message


def test_planned_relaxations_slot_exists():
    """A deliberate change is recorded in planned_relaxations, not by silence."""
    assert isinstance(SNAPSHOT["planned_relaxations"], list)


def test_append_new_only_appends(tmp_path):
    """--append-new never edits or deletes an existing snapshot entry."""
    import copy

    data = copy.deepcopy(SNAPSHOT)
    removed = data["modules"]["tmmax.fresnel"].pop("fresnel_p")
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    before = json.loads(path.read_text())

    assert api_inventory._cmd_append_new(str(path)) == 0
    after = json.loads(path.read_text())

    assert after["modules"]["tmmax.fresnel"]["fresnel_p"] == removed
    for module_name, names in before["modules"].items():
        for name, entry in names.items():
            assert after["modules"][module_name][name] == entry


def test_public_attributes():
    """Module attributes stay present; only EPSILON's value is frozen."""
    import importlib
    import sys

    for module_name, names in SNAPSHOT["attributes"].items():
        module = importlib.import_module(module_name)
        for name in names:
            assert hasattr(module, name)

    import tmmax

    assert isinstance(tmmax.__version__, str)
    assert isinstance(tmmax.description, str)
    assert isinstance(tmmax.nk_data_dir, str)
    assert tmmax.angle.EPSILON == sys.float_info.epsilon


def _param(name, kind="POSITIONAL_OR_KEYWORD", default=None):
    return {"name": name, "kind": kind, "default": default}


def _synthetic(params, defined_in="tmmax.demo", extra_names=()):
    names = {
        "f": {"defined_in": defined_in, "params": params},
    }
    for name in extra_names:
        names[name] = {"defined_in": defined_in, "params": params}
    return {"modules": {"tmmax.demo": names}, "attributes": {}}


def test_compare_rejects_param_rename():
    old = _synthetic([_param("a"), _param("b", default="'s'")])
    new = _synthetic([_param("a"), _param("c", default="'s'")])
    problems = api_inventory.compare(old, new)
    assert problems
    assert "tmmax.demo.f" in problems[0]
    assert "old params=" in problems[0]
    assert "new params=" in problems[0]


def test_compare_rejects_param_reorder():
    old = _synthetic([_param("a"), _param("b")])
    new = _synthetic([_param("b"), _param("a")])
    assert api_inventory.compare(old, new)


def test_compare_rejects_default_change():
    old = _synthetic([_param("a", default="'s'")])
    new = _synthetic([_param("a", default="'p'")])
    assert api_inventory.compare(old, new)


def test_compare_rejects_removed_function():
    old = _synthetic([_param("a")])
    new = {"modules": {"tmmax.demo": {}}, "attributes": {}}
    assert api_inventory.compare(old, new)


def test_compare_rejects_new_positional_parameter():
    old = _synthetic([_param("a")])
    new = _synthetic([_param("a"), _param("b", default="1")])
    assert api_inventory.compare(old, new)


def test_compare_accepts_new_keyword_only_parameter():
    old = _synthetic([_param("a")])
    new = _synthetic([_param("a"), _param("b", kind="KEYWORD_ONLY", default="1")])
    assert api_inventory.compare(old, new) == []


def test_compare_accepts_new_function():
    old = _synthetic([_param("a")])
    new = _synthetic([_param("a")], extra_names=("g",))
    assert api_inventory.compare(old, new) == []


def test_compare_accepts_defined_in_change():
    old = _synthetic([_param("a")], defined_in="tmmax.demo")
    new = _synthetic([_param("a")], defined_in="tmmax.elsewhere")
    assert api_inventory.compare(old, new) == []
