import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from tmmax.data import visualize_material_properties
from tmmax.plots import plot_layer_distribution, plot_material_and_thicknesses

pytestmark = pytest.mark.filterwarnings("error::matplotlib.MatplotlibDeprecationWarning")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close_all():
    yield
    plt.close("all")


@pytest.mark.parametrize("array", [np.array, jnp.array], ids=["numpy", "jax"])
def test_plot_layer_distribution_png(tmp_path, array):
    plot_layer_distribution(
        array([630.0, 200.0, 630.0]),
        array([0.1, 0.9, 0.3]),
        str(tmp_path / "layer_distribution"),
    )
    assert (tmp_path / "layer_distribution.png").read_bytes()[:8] == PNG_SIGNATURE


@pytest.mark.parametrize("array", [np.array, jnp.array], ids=["numpy", "jax"])
def test_plot_material_and_thicknesses_png(tmp_path, array):
    plot_material_and_thicknesses(
        array([100.0, 200.0, 300.0]),
        ["a", "b", "a"],
        ["a", "b"],
        str(tmp_path / "materials"),
    )
    assert (tmp_path / "materials.png").read_bytes()[:8] == PNG_SIGNATURE


def test_plot_layer_distribution_length_mismatch():
    with pytest.raises(ValueError):
        plot_layer_distribution(np.array([630.0, 200.0]), np.array([0.1, 0.9, 0.3]), None)


def test_plot_layer_distribution_shows_once(monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(1))
    plot_layer_distribution(np.array([630.0, 200.0]), np.array([0.1, 0.9]), None)
    assert len(calls) == 1


def test_plot_layer_distribution_colours(monkeypatch):
    figures = []
    monkeypatch.setattr(plt, "close", lambda fig=None: figures.append(fig))
    monkeypatch.setattr(plt, "show", lambda: None)

    distribution = np.array([0.1, 0.9, 0.3])
    plot_layer_distribution(np.ones(3), distribution, None)

    assert len(figures) == 1
    ax = figures[0].axes[0]
    assert len(ax.collections) == len(distribution)

    norm = matplotlib.colors.Normalize(vmin=distribution.min(), vmax=distribution.max())
    cmap = matplotlib.colormaps["hot"]
    for collection, value in zip(ax.collections, distribution):
        assert np.allclose(collection.get_facecolor(), cmap(norm(value)))


def test_visualize_material_properties_smoke():
    visualize_material_properties("SiO2")
    plt.close("all")
