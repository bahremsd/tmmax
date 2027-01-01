"""tmmax as a solver inside pyElli (COMM-05). Needs pyElli."""

import numpy as np
import pytest

elli = pytest.importorskip("elli")

from tmmax.ellipsometry import pyelli  # noqa: E402

WL = np.linspace(400, 900, 11)


@pytest.fixture
def sample():
    oxide = elli.Cauchy(n0=1.45, n1=36.0, n2=0, k0=0, k1=0, k2=0).get_mat()
    film, substrate = (elli.ConstantRefractiveIndex(n=n).get_mat() for n in (2.1 + 0.05j, 3.9 + 0.02j))
    return elli.Structure(elli.AIR, [elli.Layer(film, 80.0), elli.Layer(oxide, 120.0)], substrate)


def test_equals_the_builtin_solver(x64, sample):
    for angle in (50.0, 70.0):
        ref = sample.evaluate(WL, angle, solver=elli.Solver2x2)
        ours = sample.evaluate(WL, angle, solver=pyelli.solver())
        np.testing.assert_allclose(ours.psi, ref.psi, atol=1e-8)
        np.testing.assert_allclose(np.exp(1j * np.deg2rad(ours.delta)), np.exp(1j * np.deg2rad(ref.delta)), atol=1e-9)
        np.testing.assert_allclose(ours.R, ref.R, atol=1e-10)


def test_errors(x64, sample, monkeypatch):
    uniaxial = elli.UniaxialMaterial(elli.ConstantRefractiveIndex(n=1.5), elli.ConstantRefractiveIndex(n=1.6))
    tilted = elli.Structure(elli.AIR, [elli.Layer(uniaxial, 50.0)], elli.AIR)
    with pytest.raises(ValueError, match="anisotropic"):
        pyelli.stack_from_pyelli(tilted, WL)
    assert pyelli.stack_from_pyelli(sample, 500.0).n_layers == 2
