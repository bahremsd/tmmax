"""All result keys of Byrnes ``tmm`` 0.2.0 (COMPAT-02), compared with the original package."""

import numpy as np
import pytest

import tmmax.compat.tmm as ct

tmm = pytest.importorskip("tmm")
INF = np.inf
pytestmark = pytest.mark.reference


def snell(n1, n2, th):
    return tmm.snell(n1, n2, th)


CASES = {
    "lossless": ([1.0, 2.3, 1.45, 1.52], [INF, 60.0, 95.0, INF], 0.0, 550.0),
    "lossy": ([1.0, 2.2 + 0.2j, 3.3 + 0.3j, 1.0], [INF, 100.0, 300.0, INF], np.pi / 4, 400.0),
    "steep": ([1.0, 2.2 + 0.2j, 3.3 + 0.3j, 1.0], [INF, 100.0, 300.0, INF], np.deg2rad(89), 400.0),
    "metal": ([1.0, 1.46, 0.06 + 3.6j, 1.52], [INF, 80.0, 30.0, INF], 0.5, 550.0),
    "tir": ([1.52, 1.38, 1.0], [INF, 200.0, INF], 1.1, 600.0),
    "evanescent gap": ([1.52, 1.0, 1.52], [INF, 120.0, INF], 1.1, 600.0),
    "single interface": ([1.0, 1.5 + 0.1j], [INF, INF], 0.3, 600.0),
    "ten layers": ([1.0, *[2.3 + 0.01j, 1.45] * 5, 1.52], [INF, *[60.0, 95.0] * 5, INF], 0.4, 580.0),
}
_n0 = 1.5 + 0.02j
CASES["absorbing incidence"] = ([_n0, 2.2 + 0.2j, 1.2], [INF, 100.0, INF], snell(1.0, _n0, 0.5), 400.0)


def close(a, b, precision, scale=None):
    b = np.asarray(b)
    size = np.nanmax(np.abs(b), initial=0) if scale is None else scale
    np.testing.assert_allclose(a, b, atol=precision.tol(1e-4, 1e-11) * max(size, 1e-3), rtol=0)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("case", CASES)
def test_coherent_keys(precision, case, pol):
    args = CASES[case]
    ours, ref = ct.coh_tmm(pol, *args), tmm.coh_tmm(pol, *args)
    assert set(ours) == set(ref)
    for key in ("r", "t", "R", "T", "power_entering", "vw_list"):
        close(ours[key], ref[key], precision, max(1, np.abs(ref[key]).max()))
    for key in ("kz_list", "th_list"):
        close(ours[key], ref[key], precision)
    close(ct.absorp_in_each_layer(ours), tmm.absorp_in_each_layer(ref), precision, 1)
    assert sum(ct.absorp_in_each_layer(ours)) == pytest.approx(1, abs=1e-12)
    d = args[1]
    places = [(0, -30.0), (len(d) - 1, 40.0), *((i, x * d[i]) for i in range(1, len(d) - 1) for x in (0, 0.3, 1))]
    for layer, z in places:
        a, b = ct.position_resolved(layer, z, ours), tmm.position_resolved(layer, z, ref)
        for key in ("poyn", "Ex", "Ey", "Ez"):
            close(a[key], b[key], precision, 3)
        close(a["absor"], b["absor"], precision, 0.1)
    back, ref = ct.coh_tmm_reverse(pol, *args), tmm.coh_tmm_reverse(pol, *args)
    close(back["R"], ref["R"], precision, 1)
    if ref["T"] < 1e6:  # light that starts as an evanescent wave carries no power, T is then 0 / 0
        close(back["T"], ref["T"], precision, max(1, ref["T"]))


@pytest.mark.parametrize("case", [c for c in CASES if c != "single interface"])
def test_ellips(precision, case):
    args = CASES[case]
    if args[2] == 0:
        return
    ours, ref = ct.ellips(*args), tmm.ellips(*args)
    assert ours["psi"] == pytest.approx(ref["psi"], abs=precision.tol(2e-4, 1e-11))
    assert np.exp(1j * ours["Delta"]) == pytest.approx(np.exp(1j * ref["Delta"]), abs=precision.tol(1e-3, 1e-10))


def test_ellips_against_tmmax_convention(x64):
    from tmmax import ellipsometry, make_stack, spectrum

    n, d, th, lam = CASES["lossy"]
    ours = ct.ellips(n, d, th, lam)
    pd = ellipsometry.psi_delta(spectrum(make_stack(n, np.array(d[1:-1]) * 1e-9), [lam * 1e-9], [th], polarization="both"))
    assert float(np.ravel(pd.psi)[0]) == pytest.approx(ours["psi"], abs=1e-10)
    assert np.exp(1j * float(np.ravel(pd.delta)[0])) == pytest.approx(np.exp(1j * (np.pi - ours["Delta"])), abs=1e-9)


INCOHERENT = {
    "glass": ([1.0, 1.52 + 1e-6j, 1.0], [INF, 1e6, INF], "iii"),
    "coated": ([1.0, 2.3 + 0.01j, 1.45, 1.52 + 1e-6j, 1.0], [INF, 60, 95, 1e6, INF], "iccii"),
    "both sides": ([1.0, 2.3, 1.52 + 1e-6j, 0.06 + 3.6j, 1.45, 1.33], [INF, 60, 1e6, 20, 80, INF], "icicci"),
    "two sheets": ([1.0, 1.52, 1.4 + 1e-5j, 1.52, 1.0], [INF, 1e5, 2e5, 3e5, INF], "iiiii"),
    "two sheets with film": ([1.0, 1.52, 2.0 + 0.1j, 1.5, 1.7 + 2j], [INF, 1e5, 100, 3e5, INF], "iicii"),
    "all coherent": ([1.0, 2.2 + 0.2j, 3.3 + 0.3j, 1.0], [INF, 100.0, 300.0, INF], "icci"),
    "bare": ([1.0, 1.5], [INF, INF], "ii"),
}


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("theta", [0.0, 0.8])
@pytest.mark.parametrize("case", INCOHERENT)
def test_incoherent_keys(precision, case, theta, pol):
    n, d, c = INCOHERENT[case]
    args = pol, n, d, list(c), theta, 550.0
    ours, ref = ct.inc_tmm(*args), tmm.inc_tmm(*args)
    assert set(ref) <= set(ours)
    for key in ("R", "T", "VW_list", "stackFB_list", "power_entering_list"):
        close(ours[key], ref[key], precision, 1)
    for key in (
        "stack_d_list",
        "all_from_inc",
        "inc_from_all",
        "all_from_stack",
        "inc_from_stack",
        "stack_from_inc",
        "num_stacks",
        "num_inc_layers",
        "num_layers",
        "stack_from_all",
    ):
        assert repr(ours[key]).replace("np.float64", "").replace("(", "").replace(")", "") == repr(ref[key]).replace("np.float64", "").replace(
            "(", ""
        ).replace(")", ""), key
    assert len(ours["coh_tmm_data_list"]) == ref["num_stacks"]
    close(ct.inc_absorp_in_each_layer(ours), tmm.inc_absorp_in_each_layer(ref), precision, 1)


def test_positions():
    d = [INF, 10.0, 20.0, INF]
    for z in (-1.0, 0.0, 9.0, 10.0, 25.0, 30.0, 45.0):
        assert ct.find_in_structure_with_inf(d, z) == tmm.find_in_structure_with_inf(d, z)
    np.testing.assert_array_equal(ct.layer_starts(d), tmm.layer_starts(d))
    np.testing.assert_array_equal(ct.layer_starts([INF, INF]), tmm.layer_starts([INF, INF]))
    with pytest.raises(ValueError, match="finite"):
        ct.find_in_structure(d, 1.0)
    data = ct.coh_tmm("s", *CASES["lossy"])
    for layer, z in ((1, -1.0), (1, 101.0), (0, 1.0)):
        with pytest.raises(AssertionError):
            ct.position_resolved(layer, z, data)


def test_length_unit_and_opaque_layer(x64):
    n, d, th, lam = CASES["lossy"]
    a = ct.position_resolved(1, 20.0, ct.coh_tmm("p", n, d, th, lam))
    b = ct.position_resolved(1, 0.020, ct.coh_tmm("p", n, np.array(d) * 1e-3, th, lam * 1e-3))
    assert b["absor"] == pytest.approx(1e3 * a["absor"], rel=1e-10) and b["poyn"] == pytest.approx(a["poyn"], rel=1e-10)
    thick = "s", [1.0, 0.2 + 5j, 1.5], [INF, 5e4, INF], 0.0, 550.0
    ours = ct.coh_tmm(*thick)
    assert np.isfinite(ours["vw_list"]).all() and ours["R"] == pytest.approx(tmm.coh_tmm(*thick)["R"], abs=1e-12)
    assert ct.absorp_in_each_layer(ours)[1] == pytest.approx(1 - ours["R"], abs=1e-12)


def test_the_original_examples(x64):
    """``tmm.tests`` of the original package with our functions in place of the originals."""
    pol, n, d, th, lam = "p", [1, 2.2 + 0.2j, 3.3 + 0.3j, 1], [INF, 100, 300, INF], np.pi / 4, 400
    data = ct.coh_tmm(pol, n, d, th, lam)
    # derivative of the Poynting vector is the absorption (position_resolved_test2)
    z, h = 37.0, 1e-3
    slope = (ct.position_resolved(1, z + h, data)["poyn"] - ct.position_resolved(1, z - h, data)["poyn"]) / (2 * h)
    assert ct.position_resolved(1, z, data)["absor"] == pytest.approx(-slope, rel=1e-6)
