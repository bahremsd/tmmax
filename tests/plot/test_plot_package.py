"""tmmax.plot (PLOT-02, 03, 04): content of the artists, no windows, no files."""

import importlib.util
import pathlib
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import tmmax  # noqa: E402
from tmmax import plot  # noqa: E402
from tmmax.color import ColorChart, ColorResult  # noqa: E402
from tmmax.fields import FieldProfile, LayerAbsorption  # noqa: E402
from tmmax.manufacturing import MCResult, RankResult, YieldResult  # noqa: E402
from tmmax.pv import CurrentLosses, Generation, loss_rows  # noqa: E402

WL = np.linspace(400e-9, 800e-9, 5)
spec = importlib.util.spec_from_file_location("legacy_plots_115", pathlib.Path(__file__).parents[1] / "reference" / "legacy_plots_115.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


@pytest.fixture(autouse=True)
def quiet(monkeypatch, request):
    if "legacy" not in request.node.name:
        for name in ("show", "savefig", "close"):
            monkeypatch.setattr(plt, name, lambda *a, _n=name, **k: pytest.fail(f"plt.{_n} was called"))
    yield
    monkeypatch.undo()
    plt.close("all")


@pytest.mark.parametrize("n", [2, 6])
@pytest.mark.parametrize("array", [np.array, jnp.array])
def test_legacy_wrappers_save_the_same_bytes(tmp_path, n, array):
    d = array(np.array([100.0, 3.0, 50.0, 80.0, 20.0, 60.0])[:n])
    names = ["SiO2", "TiO2", "SiO2", "Si", "TiO2", "SiO2"][:n]
    from tmmax import plots

    for module, tag in ((legacy, "old"), (plots, "new")):
        module.plot_material_and_thicknesses(d, names, ["SiO2", "TiO2", "Si"], str(tmp_path / f"{tag}_a"))
        module.plot_layer_distribution(d, array(np.linspace(0, 1, n)), str(tmp_path / f"{tag}_b"))
    for kind in "ab":
        assert (tmp_path / f"old_{kind}.png").read_bytes() == (tmp_path / f"new_{kind}.png").read_bytes()


def test_stack_plots():
    fig, axes = plt.subplots(1, 2)
    size = tuple(fig.get_size_inches())
    assert plot.plot_stack([1e-7, 2e-7], ["a", "b"], ax=axes[0]) == (fig, axes[0])
    assert [t.get_text() for t in axes[0].texts] == ["100 nm", "200 nm"] and len(axes[0].patches) == 2
    _, ax = plot.plot_layer_values([1e-7, 2e-7], jnp.array([0.0, 1.0]), ax=axes[1], title="x")
    faces = [c.get_facecolor()[0] for c in ax.collections[:2]]
    np.testing.assert_allclose(faces, [matplotlib.colormaps["hot"](0.0), matplotlib.colormaps["hot"](1.0)])
    assert tuple(fig.get_size_inches()) == size and plt.get_fignums() == [fig.number]
    with pytest.raises(ValueError, match="one entry per layer"):
        plot.plot_layer_values([1.0], [1.0, 2.0])


def test_spectrum_plots():
    s = tmmax.spectrum(tmmax.make_stack([1.0, 2.0, 1.5], [1e-7]), WL, [0.0, 0.5])
    _, ax = plot.plot_spectrum(WL, s, quantities=("R", "T", "A"), angle_index=1)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), s.R[1])
    np.testing.assert_allclose(ax.lines[0].get_xdata(), WL * 1e9)
    _, ax = plot.plot_spectrum(WL, {"R": s.R}, quantities=("R",), labels=["x"])
    assert ax.get_legend().texts[0].get_text() == "x"
    fig, ax = plot.plot_spectrum_map(WL, [0.0, 0.5], s.R)
    assert ax.collections[0].get_array().size == 10 and len(fig.axes) == 2
    with pytest.raises(IndexError, match="2 angles"):
        plot.plot_spectrum(WL, s, angle_index=2)
    with pytest.raises(TypeError, match="outside jit"):
        jax.jit(lambda w: plot.plot_spectrum(w, s))(WL)


ABSORPTION = LayerAbsorption(np.full((1, 5), 0.2), np.full((1, 5), 0.1), np.full((1, 5, 2), 0.35), np.full((1, 5), 0.8))


def test_absorption_plot():
    from matplotlib.collections import PolyCollection

    _, ax = plot.plot_layer_absorption(ABSORPTION, WL, layer_labels=["ITO", "Si"], active_layers=[1])
    areas = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(areas) == 4 and ax.get_ylim() == (0, 1) and areas[-1].get_paths()[0].vertices[:, 1].max() == pytest.approx(1)
    _, ax = plot.plot_layer_absorption(ABSORPTION._replace(T=np.zeros((1, 5))), WL, layer_labels=["ITO", "Si"])
    assert ax.collections[-1].get_hatch() == "//"
    _, ax = plot.plot_layer_absorption(ABSORPTION, WL, layer_labels=["ITO", "Si"], stacked=False)
    assert len(ax.lines) == 3
    with pytest.raises(ValueError, match="2 names"):
        plot.plot_layer_absorption(ABSORPTION, WL, layer_labels=["ITO"])


def test_loss_bars():
    losses = CurrentLosses(*(np.array(x, float) for x in ([400], [40], [10], [[30, 0]], [[0, 300]], [[0, 20]])))
    _, ax = plot.plot_current_losses(losses, layer_labels=["ITO", "Si"])
    rows = loss_rows(losses, ["ITO", "Si"])
    assert len(ax.patches) == len(rows)
    np.testing.assert_allclose([p.get_width() for p in ax.patches], [v for _, v in rows], rtol=1e-6)


def test_field_plots():
    z = np.linspace(0, 3e-7, 12)
    index = np.repeat([1, 2, 3], 4)
    p = FieldProfile(z, index, intensity=np.ones((1, 5, 12)), absorption=np.ones((1, 5, 12)))
    _, ax = plot.plot_field_profile(p, layer_labels=["a", "b", "c"])
    assert [t.get_text() for t in ax.texts] == ["a", "b", "c"] and len(ax.patches) == 3
    _, ax = plot.plot_absorption_map(p, WL)
    assert ax.collections[0].get_array().shape == (12, 5) and len(ax.lines) == 2
    _, ax = plot.plot_generation(Generation(z, index - 1, np.full((1, 12), 1e27)), layer_labels=["a", "b", "c"])
    assert ax.lines[0].get_ydata()[0] == pytest.approx(1e21) and ax.get_yscale() == "log"
    with pytest.raises(ValueError, match="poynting_z"):
        plot.plot_field_profile(p, layer_labels=[], quantity="poynting_z")


def color(rgb, gamut=None):
    rgb = np.asarray(rgb, float)
    return ColorResult(rgb, rgb, rgb * 50, rgb, rgb[..., 0], rgb, gamut)


def test_color_plots():
    fig, ax = plot.plot_swatches(color([[0.2, 0.4, 0.6], [1, 0, 0]]), names=["x", "y"], show_lab=True)
    fig.canvas.draw()
    x, y = ax.transData.transform((0, 0)).astype(int)
    pixel = np.asarray(fig.canvas.buffer_rgba())[-y, x, :3]
    np.testing.assert_allclose(pixel, np.round(255 * np.array([0.2, 0.4, 0.6])), atol=1)
    rgb = np.random.default_rng(0).uniform(size=(6, 3))
    strip = ColorChart((np.linspace(0, 1e-7, 6),), color(rgb, np.array([1, 1, 0, 1, 1, 1], bool)))
    _, ax = plot.plot_color_strip(strip, tick_every=20)
    np.testing.assert_array_equal(ax.images[0].get_array()[0], rgb)
    assert len(ax.lines[0].get_xdata()) == 1
    chart = ColorChart((np.linspace(0, 1e-7, 6), np.linspace(0, 1, 6)), color(np.ones((6, 6, 3))))
    assert plot.plot_color_map(chart)[1].get_xlabel() == "Angle (deg)"
    _, ax = plot.plot_chromaticity_diagram([[0.3, 0.3], [0.4, 0.4]], trajectory_labels=["a", "b"], gamut="P3")
    assert ax.lines[0].get_xdata().max() == pytest.approx(0.7347, abs=1e-3)  # the red end of the locus
    _, ax = plot.plot_ab_plane(np.array([[50, 1, 2.0], [50, 2, 2]]), tolerance_ellipses=np.diag([4.0, 1.0]))
    assert len(ax.patches) == 2 and sorted([ax.patches[0].width, ax.patches[0].height]) == pytest.approx([2, 4])
    with pytest.raises(ValueError, match="one axis"):
        plot.plot_color_strip(chart)
    with pytest.raises(ValueError, match="rgb_space"):
        plot.plot_swatches(color([[0, 0, 0]])._replace(rgb=None))


def test_manufacturing_plots():
    q = np.stack([np.full((1, 5), 0.1), np.full((1, 5), 0.3)])
    mc = MCResult(*(np.full((1, 5), v) for v in (0.2, 0.21, 0.01, 0.01, 0.01)), q, np.array([0.05, 0.95]), None, None, np.array(9))
    _, ax = plot.plot_mc_envelope(WL, mc)
    y = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert y.min() == pytest.approx(0.1) and y.max() == pytest.approx(0.3) and len(ax.lines) == 2
    with pytest.raises(ValueError, match="levels="):
        plot.plot_mc_envelope(WL, mc._replace(quantiles=None))
    jac = np.random.default_rng(0).normal(size=(1, 5, 3)) * 1e9
    _, ax = plot.plot_sensitivity_map(WL, jac)
    np.testing.assert_allclose(ax.collections[0].get_array(), jac[0].T * 1e-9)
    _, ax = plot.plot_layer_ranking(RankResult(np.array([1.0, 3.0, 2.0]), np.array([1, 2, 0])), top=2)
    assert [p.get_height() for p in ax.patches] == [3.0, 2.0]
    _, ax = plot.plot_yield_histogram(np.arange(100), limits=(10, None), yield_result=YieldResult(0.9, 0.85, 0.95, 100))
    assert sum(p.get_height() for p in ax.patches) == 100 and len(ax.lines) == 1 and "90.0%" in ax.get_title()
    fig, _ = plot.plot_thickness_maps(np.ones((4, 4, 5)) * 1e-7, layers=[0, 3], extent=(0, 0.1, 0, 0.1))
    assert sum(bool(a.images) for a in fig.axes) == 2


def test_plot_nk():
    _, ax = plot.plot_nk(["SiO2_Malitson1965", "Ag_Jiang2016"], x="energy", log_k=True)
    assert len(ax.lines) == 2 and "energy" in ax.get_xlabel()
    _, ax = plot.plot_nk(tmmax.materials.constant(1.5), WL)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), 1.5)


def test_matplotlib_stays_out():
    code = "import sys, tmmax, tmmax.plot, tmmax.plots; assert 'matplotlib' not in sys.modules; assert 'plot_nk' in dir(tmmax.plot)"
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(AttributeError):
        plot.nothing


def test_dispersion_map(x64):
    """One layer: the drawn branch and the light lines lie where the analytic modes of the slab and the indices say."""
    from tmmax.experimental import modes

    wl, xi = np.linspace(1.4e-6, 1.6e-6, 9), np.linspace(1.3, 2.1, 30)
    guide = tmmax.make_stack([1.0, 2.0, 1.45], [600e-9])
    exact = np.array([np.max(np.asarray(modes.slab_modes(1.45, 2.0, 1.0, 600e-9, w))) for w in wl])
    branch, _ = modes.follow_modes(guide, wl, exact[:1])
    values = modes.dispersion_map(guide, wl, xi, polarization="s")
    lines = {"glass": 1.45, "air": np.ones(9)}
    _, ax = plot.plot_dispersion_map(wl, xi, values, branches=branch, light_lines=lines)
    assert ax.collections[0].get_array().shape == (30, 9)
    mode, glass, air = ax.lines
    np.testing.assert_allclose(mode.get_xdata(), wl * 1e9)
    np.testing.assert_allclose(mode.get_ydata(), exact, rtol=1e-9)
    np.testing.assert_allclose(glass.get_ydata(), 1.45)
    assert ax.get_ylim() == (1.3, 2.1)
    _, ax = plot.plot_dispersion_map(wl, xi, values, light_lines={"air": 1.0}, axes="omega_kx")
    k, energy = ax.lines[0].get_xdata(), ax.lines[0].get_ydata()
    np.testing.assert_allclose(energy * 1.602176634e-19, 6.62607015e-34 * 299792458 * k * 1e6 / (2 * np.pi), rtol=1e-9)  # E = h c k / 2 pi
    with pytest.raises(ValueError, match="n_xi, n_wl"):
        plot.plot_dispersion_map(wl, xi, np.asarray(values).T)
    with pytest.raises(ValueError, match="omega_kx"):
        plot.plot_dispersion_map(wl, xi, values, axes="k")
