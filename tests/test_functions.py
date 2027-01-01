import pathlib

import pytest

from tmmax.data import add_material_to_nk_database, create_data, visualize_material_properties

# ---------- TEST FOR visualize_material_properties ----------


@pytest.mark.parametrize(
    "logX, logY",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_visualize_material_properties_creates_file(tmp_path, logX, logY):
    """
    Test visualize_material_properties function with different log scales.
    Checks if the PNG file is correctly created in the specified folder.
    """
    folder_path = tmp_path / f"SiO2_logX_{logX}_logY_{logY}"
    folder_path.mkdir()

    # Call the function
    visualize_material_properties(material_name="SiO2", logX=logX, logY=logY, eV=True, savefig=True, save_path=str(folder_path))

    # Assert PNG file exists
    expected_file = folder_path / "SiO2_nk_plot.png"
    assert expected_file.exists(), f"Expected file {expected_file} does not exist."


# ---------- TEST FOR add_material_to_nk_database ----------


def test_add_material_to_nk_database_creates_csv(nk_db, sample_dummy_wavelengths, sample_dummy_n, sample_dummy_k):
    """
    Test add_material_to_nk_database against the private nk database copy.

    The function must write ``dummy_material.csv`` and ``dummy_material.npy`` into
    the redirected database, leave the packaged database untouched, and the new
    material must be loadable with the expected shape.
    """
    import tmmax

    material_name = "dummy_material"
    csv_path = nk_db / "csv" / f"{material_name}.csv"
    npy_path = nk_db / "numpy" / f"{material_name}.npy"

    # Call the function
    add_material_to_nk_database(
        wavelength_arr=sample_dummy_wavelengths,
        refractive_index_arr=sample_dummy_n,
        extinction_coeff_arr=sample_dummy_k,
        material_name=material_name,
    )

    # Both files were created in the private copy
    assert csv_path.exists(), f"Expected CSV file was not created at {csv_path}"
    assert npy_path.exists(), f"Expected NPY file was not created at {npy_path}"

    # The new material loads with the expected shape
    assert create_data([material_name]).shape == (1, 3, 100)

    # The real package folder was not written to
    package_data = pathlib.Path(tmmax.__file__).resolve().parent / "nk_data"
    strays = list(package_data.rglob(f"{material_name}*"))
    assert strays == [], f"test wrote into the package: {strays}"
