"""User materials, lab libraries and the legacy database writer (MAT-05)."""

import jax.numpy as jnp
import numpy as np
import pytest

import tmmax
from tmmax.io import from_file, load_material, open_library, save_user_material, user_data_dir
from tmmax.materials import from_arrays
from tmmax.materials.validate import validate_table


@pytest.fixture
def user_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TMMAX_DATA_DIR", str(tmp_path / "user"))
    return tmp_path / "user"


def _film(name="MyFilm"):
    return from_arrays([300, 500, 900], [2.1, 2.0, 1.9], [0.1, 0.01, 0.0], unit="nm", name=name, source="lab")


def test_round_trip(user_dir, precision):
    path = save_user_material(_film(), "MyFilm")
    assert path == user_dir / "numpy" / "MyFilm.npy" and user_data_dir() == user_dir
    back = load_material("MyFilm")
    assert back.meta.source == "lab"
    np.testing.assert_allclose(back.n, _film().n)
    np.testing.assert_allclose(back.wavelength_m, _film().wavelength_m, rtol=1e-6)
    wl = np.linspace(3.5e-7, 8e-7, 9)
    a = tmmax.spectrum(tmmax.make_stack(["Air", "MyFilm", "SiO2"], [2e-7]), wl)
    b = tmmax.spectrum(tmmax.make_stack(["Air", _film(), "SiO2"], [2e-7]), wl)
    np.testing.assert_allclose(a.R, b.R, atol=2e-6)


def test_legacy_tmm_finds_user_materials(user_dir):
    from tmmax.tmm import tmm

    save_user_material(_film(), "MyFilm")
    R, _ = tmm(["Air", "MyFilm", "SiO2"], jnp.array([1e-7]), jnp.array([5e-7]), jnp.array([0.0]))
    assert np.isfinite(R).all()


def test_refusals(user_dir):
    with pytest.raises(ValueError, match="built-in"):
        save_user_material(_film(), "SiO2")
    save_user_material(_film(), "A")
    with pytest.raises(FileExistsError):
        save_user_material(_film(), "A")
    save_user_material(_film(), "A", overwrite=True)
    for bad in ("a/b", "..", "a\\b", "", "ref.info-x", "x" * 65):
        with pytest.raises(ValueError, match="invalid material name"):
            save_user_material(_film(), bad)
    with pytest.raises(ValueError, match="not valid"):
        save_user_material(from_arrays([1, 2], [1.5, 1.5], [-0.1, 0], unit="um"), "Gain")
    with pytest.raises(LookupError):
        load_material("Nothing")


def test_lab_library_beats_the_user_folder(user_dir, tmp_path):
    lab = tmp_path / "lab"
    (lab / ".git").mkdir(parents=True)  # a repository of the lab: other folders do not disturb
    save_user_material(from_arrays([1, 2], [3.0, 3.0], unit="um"), "X", database=lab)
    save_user_material(_film(), "Y", database=lab)
    save_user_material(from_arrays([1, 2], [2.0, 2.0], unit="um"), "X")
    library = open_library(lab)
    assert library.names == ("X", "Y")
    assert float(load_material("X", database=library).n[0]) == 3.0 and float(load_material("X").n[0]) == 2.0
    stack = tmmax.make_stack(["Air", "X", "SiO2"], [1e-7], database=lab)
    assert float(stack.materials[1].n[0]) == 3.0
    with pytest.raises(tmmax.validate.UnknownMaterialError, match="'MyLabFilm'"):
        make = save_user_material(_film(), "MyLabFilm", database=lab)
        assert make.exists()
        tmmax.make_stack(["Air", "MyLabFlm", "SiO2"], [1e-7], database=lab)
    with pytest.raises(FileNotFoundError):
        open_library(tmp_path / "missing")


def test_from_file(tmp_path):
    path = tmp_path / "film.txt"
    path.write_text("# lab file\nwl;n;k;T\n400;1.6;0.1;5\n500;1.5;0.0;5\n")
    m = from_file(path, unit="nm", columns=("wl", "n", "k", "T"))
    assert m.meta.name == "film" and m.n.tolist() == pytest.approx([1.6, 1.5])
    table = np.stack([np.asarray(m.wavelength_m) * 1e6, m.n, m.k])
    assert not [i for i in validate_table(*table, name="film") if i.severity == "error"]


def test_writer_message_database_and_read_only_fallback(nk_db, user_dir, tmp_path, capsys, monkeypatch):
    from tmmax.data import add_material_to_nk_database as add

    args = jnp.array([1.0, 2.0]), jnp.array([1.5, 1.5]), jnp.array([0.0, 0.0])
    add(*args, "Foo")
    assert capsys.readouterr().out == "'Foo.csv' created successfully.\n"
    add(*args, "Foo")
    assert capsys.readouterr().out == "'Foo.csv' recreated successfully.\n"
    add(*args, "Bar", database=tmp_path / "db")
    assert (tmp_path / "db" / "numpy" / "Bar.npy").exists() and not (nk_db / "numpy" / "Bar.npy").exists()
    monkeypatch.setattr("tmmax.data.os.access", lambda *a: False)
    with pytest.warns(UserWarning, match="read-only"):
        add(*args, "Baz")
    assert (user_dir / "numpy" / "Baz.npy").exists()
