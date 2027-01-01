"""Statements of the specialist modules and the tests that settle them.

``python tests/advanced/claims.py [module]`` runs the tests and prints one line per statement. A module may leave ``tmmax.experimental`` only when all of its
statements pass.
"""

CLAIMS = {
    "aniso": {
        "Delta matrix, also with magnetoelectric terms": "experimental/aniso/test_applications.py::test_bianisotropic_matrix",
        "order of Psi and sign of r_p": "experimental/aniso/test_solver.py::test_isotropic_limit",
        "uniaxial film, axis along z": "experimental/aniso/test_solver.py::test_uniaxial_film_closed_form",
        "waves of tilted crystals": "experimental/aniso/test_solver.py::test_crystal_waves",
        "general stacks against Maxwell's equations": "experimental/aniso/test_solver.py::test_against_the_oracle",
        "general stacks against PyMoosh 4.0.1": "advanced/test_cross_codes.py::test_pymoosh_anisotropic",
        "power flow into a birefringent substrate": "experimental/aniso/test_solver.py::test_anisotropic_exit",
        "reciprocity": "experimental/aniso/test_solver.py::test_reciprocity",
        "thick absorbing layers": "experimental/aniso/test_solver.py::test_thick_absorbing_layers",
        "single precision": "experimental/aniso/test_solver.py::test_single_precision",
        "sign of Delta in generalized ellipsometry": "experimental/aniso/test_applications.py::test_isotropic_outputs",
        "right and left circular light": "experimental/aniso/test_applications.py::test_handedness",
        "reflection band and handedness of a helix": "experimental/aniso/test_applications.py::test_cholesteric_band",
        "helix against the exact solution": "experimental/aniso/test_applications.py::test_helix_against_the_exact_solution",
        "polar Kerr effect": "experimental/aniso/test_applications.py::test_polar_kerr_of_a_bulk_magnet",
        "Faraday effect": "experimental/aniso/test_applications.py::test_faraday_slab",
        "indices n + kappa and n - kappa": "experimental/aniso/test_applications.py::test_circular_waves",
        "rotation 2 pi kappa d / wavelength": "experimental/aniso/test_applications.py::test_rotation_of_a_matched_slab",
        "natural activity cancels in a double pass": "experimental/aniso/test_applications.py::test_natural_activity_cancels_on_the_way_back",
        "incoherent crystal plates": "experimental/aniso/test_applications.py::test_thick_crystal",
    },
    "xrr": {
        "Parratt recursion with roughness": "experimental/test_xrr.py::test_against_parratt",
        "total reflection, tail q^-4, scale invariance": "experimental/test_xrr.py::test_limits",
        "fringe spacing 2 pi / d": "experimental/test_xrr.py::test_fringes_of_a_gold_film",
        "same numbers as the optical solver": "experimental/test_xrr.py::test_against_the_optical_solver",
        "units and roughness index of refnx 0.1.68": "advanced/test_cross_codes.py::test_refnx",
        "smearing: sigma and full width": "experimental/test_xrr.py::test_resolution",
        "footprint": "experimental/test_xrr.py::test_footprint",
        "scattering lengths": "experimental/test_xrr.py::test_composition",
    },
    "graded": {
        "second order of the staircase": "test_advanced_interfaces.py",
    },
}


def run(module):
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parents[1]
    good = True
    for claim, test in CLAIMS[module].items():
        ok = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(root / test)], capture_output=True, cwd=root.parent).returncode == 0
        good &= ok
        print(f"{'ok    ' if ok else 'FAILED'} {module}: {claim}")
    return good


if __name__ == "__main__":
    import sys

    results = [run(m) for m in (sys.argv[1:] or CLAIMS)]
    sys.exit(not all(results))
