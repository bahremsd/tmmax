"""Drop-in replacement for Byrnes' ``tmm`` 0.2.0, computed by ``tmmax.core``.

Functions, argument order, units and result keys are those of ``tmm`` (S. J. Byrnes, arXiv:1603.02720). Plain Python and NumPy values go in and NumPy
values come out, one wavelength and one angle per call. ``d_list`` and ``lam_vac`` may use any common length unit, ``th_0`` is in radians and
``n = n + ik`` has ``k > 0`` for loss.

The formulas for the angles, the Poynting vector and the bookkeeping of incoherent stacks follow the original code:
Copyright (C) 2012-2020 Steven Byrnes, MIT licence.
"""

from __future__ import annotations

import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .. import core
from .convert import to_byrnes_vw

__all__ = [
    "ByrnesResult",
    "absorp_in_each_layer",
    "coh_tmm",
    "coh_tmm_reverse",
    "ellips",
    "find_in_structure",
    "find_in_structure_with_inf",
    "inc_absorp_in_each_layer",
    "inc_tmm",
    "layer_starts",
    "position_resolved",
    "unpolarized_RT",
]

#: Byrnes ``tmm_core.EPSILON``.
EPSILON = 2.220446049250313e-16

#: The only global state in the adapter: the once-per-process float32 warning.
_FLOAT32_WARNED = False


class _InputError(ValueError, AssertionError):
    """Byrnes uses ``assert`` in ``coh_tmm``; catch it either way."""


class ByrnesResult(dict):
    """The result dictionary; every key of Byrnes' result is present."""


def _warn_float32():
    global _FLOAT32_WARNED
    if not jax.config.jax_enable_x64 and not _FLOAT32_WARNED:
        _FLOAT32_WARNED = True
        warnings.warn(
            "tmmax.compat.tmm runs in float32; results match Byrnes tmm to "
            "~1e-5 (up to ~3e-4 at 1000 layers). Set jax_enable_x64 for "
            "float64 agreement.",
            UserWarning,
            stacklevel=3,
        )


def _is_forward_angle(n, theta):
    """Byrnes' forward-angle test (the real-input branch used here)."""
    ncostheta = n * np.cos(theta)
    if abs(np.imag(ncostheta)) > 100 * EPSILON:
        answer = np.imag(ncostheta) > 0
    else:
        answer = np.real(ncostheta) > 0
    return bool(answer)


def _not_vectorized(lam_vac, th_0):
    lam_bad = hasattr(lam_vac, "size") and lam_vac.size > 1
    th_bad = hasattr(th_0, "size") and th_0.size > 1
    return bool(lam_bad or th_bad)


def _snell(n_1, n_2, th_1):
    th_2 = np.lib.scimath.arcsin(n_1 * np.sin(th_1) / n_2)
    return th_2 if _is_forward_angle(n_2, th_2) else np.pi - th_2


def _list_snell(n, th_0):
    """Angles in all media; only the first and the last must be the forward ones."""
    angles = np.lib.scimath.arcsin(n[0] * np.sin(th_0) / n)
    for i in (0, -1):
        if not _is_forward_angle(n[i], angles[i]):
            angles[i] = np.pi - angles[i]
    return angles


def _prepare_coh(n_list, d_list, th_0, lam_vac):
    """Byrnes ``coh_tmm`` input checks."""
    n_arr = np.asarray(n_list, dtype=complex)
    d_arr = np.asarray(d_list, dtype=float)
    if _not_vectorized(lam_vac, th_0):
        raise ValueError("This function is not vectorized; you need to run one calculation at a time (1 wavelength, 1 angle, etc.)")
    if n_arr.ndim != 1 or d_arr.ndim != 1 or n_arr.size != d_arr.size:
        raise ValueError("Problem with n_list or d_list!")
    if not (d_arr[0] == np.inf and d_arr[-1] == np.inf):
        raise _InputError("d_list must start and end with inf!")
    if abs((n_arr[0] * np.sin(th_0)).imag) >= 100 * EPSILON or not _is_forward_angle(n_arr[0], th_0):
        raise _InputError("Error in n0 or th0!")
    return n_arr, d_arr


@partial(jax.jit, static_argnames=("pol",))
def _solve(n, d, xi, q0, pol):
    """One point at the wavelength 1 µm (all lengths are scaled to it)."""
    out = core.coherent_point(n, d, 1e-6, xi, q0=q0, polarization=pol, outputs=frozenset({"rt", "amplitudes"}))
    return out.r, out.t, out.R, out.T, to_byrnes_vw(out, d, jnp.asarray(1e-6)), out.layers.q


@partial(jax.jit, static_argnames=("incoherent", "pol"))
def _solve_incoherent(n, d, xi, q0, incoherent, pol):
    out = core.incoherent_point(n, d, 1e-6, xi, q0=q0, incoherent=incoherent, polarization=pol, outputs=frozenset({"rt", "intensities"}))
    return out.R, out.T, out.info.V, out.info.W, out.info.F, out.info.B


def _kernel_inputs(n, d, th_0, lam_vac):
    complex_type = jnp.result_type(float, 1j)
    xi, q0 = (n[0] * np.sin(th_0)).real, n[0] * np.cos(th_0)
    grazing = abs(np.cos(th_0)) < 0.2  # q0 keeps its digits there; elsewhere xi is the better input
    q0 = jnp.asarray(q0, complex_type) if grazing else None
    return jnp.asarray(n, complex_type), jnp.asarray(d[1:-1] * (1e-6 / lam_vac)), jnp.asarray(xi), q0


def _entering(pol, r, n_i, th_i):
    c = np.cos(th_i) if pol == "s" else np.conj(np.cos(th_i))
    flux = n_i * c * ((1 + np.conj(r)) * (1 - r) if pol == "s" else (1 + r) * (1 - np.conj(r)))
    return np.float64(flux.real / (n_i * c).real)


def _validate_inc(n_arr, d_arr, c_list):
    """Byrnes ``inc_tmm``/``inc_group_layers`` checks, in Byrnes order."""
    if n_arr.ndim != 1 or d_arr.ndim != 1:
        raise ValueError("Problem with n_list or d_list!")
    if d_arr[0] != np.inf or d_arr[-1] != np.inf:
        raise ValueError("d_list must start and end with inf!")
    if c_list[0] != "i" or c_list[-1] != "i":
        raise ValueError('c_list should start and end with "i"')
    if not n_arr.size == d_arr.size == len(c_list):
        raise ValueError("List sizes do not match!")
    if any(entry not in ("c", "i") for entry in c_list):
        raise ValueError("Error: c_list entries must be 'i' or 'c'!")


def coh_tmm(pol, n_list, d_list, th_0, lam_vac):
    """Coherent stack. Keys: ``r t R T power_entering vw_list kz_list th_list`` and the inputs."""
    if pol not in ("s", "p"):
        raise ValueError("Polarization must be 's' or 'p'")
    _warn_float32()
    n, d = _prepare_coh(n_list, d_list, th_0, lam_vac)
    r, t, R, T, vw, q = (np.asarray(x) for x in _solve(*_kernel_inputs(n, d, th_0, lam_vac), pol))
    th_list = _list_snell(n, th_0)
    cosines = n * np.cos(th_list)
    vw = np.array(vw, complex)
    # Byrnes takes either root of the normal wavevector inside the stack; with the other root the two waves change places.
    flip = np.abs(cosines + q) < np.abs(cosines - q)
    flip[[0, -1]] = False
    vw[flip] = vw[flip][:, ::-1]
    vw[0] = 0
    return ByrnesResult(
        r=complex(r),
        t=complex(t),
        R=np.float64(R),
        T=np.float64(T),
        power_entering=_entering(pol, complex(r), n[0], th_0),
        vw_list=vw,
        kz_list=2 * np.pi * cosines / lam_vac,
        th_list=th_list,
        pol=pol,
        n_list=np.asarray(n_list),
        d_list=d,
        th_0=th_0,
        lam_vac=lam_vac,
    )


def coh_tmm_reverse(pol, n_list, d_list, th_0, lam_vac):
    """The same stack with light from the other side; ``th_0`` is still the angle in the first medium."""
    if pol not in ("s", "p"):
        raise ValueError("Polarization must be 's' or 'p'")
    if _not_vectorized(lam_vac, th_0):
        raise ValueError("This function is not vectorized; you need to run one calculation at a time (1 wavelength, 1 angle, etc.)")
    n_arr = np.asarray(n_list, dtype=complex)
    if n_arr.ndim != 1 or np.ndim(d_list) != 1 or n_arr.size != np.size(d_list):
        raise ValueError("Problem with n_list or d_list!")
    th_f = np.real_if_close(_snell(n_arr[0], n_arr[-1], th_0))[()]
    return coh_tmm(pol, n_list[::-1], d_list[::-1], th_f, lam_vac)


def unpolarized_RT(n_list, d_list, th_0, lam_vac):
    """Average of the s and p results."""
    s_data, p_data = (coh_tmm(pol, n_list, d_list, th_0, lam_vac) for pol in "sp")
    return {key: np.float64((s_data[key] + p_data[key]) / 2.0) for key in ("R", "T")}


def ellips(n_list, d_list, th_0, lam_vac):
    """``psi`` and ``Delta`` in radians with Byrnes' sign: ``Delta = angle(-rp / rs)``.

    ``tmmax.ellipsometry`` uses the Nebraska convention, ``pi - Delta`` of this function.
    """
    rs, rp = (coh_tmm(pol, n_list, d_list, th_0, lam_vac)["r"] for pol in "sp")
    return {"psi": np.arctan(abs(rp / rs)), "Delta": np.angle(-rp / rs)}


def position_resolved(layer, distance, coh_tmm_data):
    """Poynting vector ``poyn``, absorbed power per length ``absor`` and field ``Ex Ey Ez`` at one depth.

    ``distance`` counts from the top of ``layer``; in layer 0 it is negative.
    """
    data = coh_tmm_data
    if not (layer >= 1 and 0 <= distance <= data["d_list"][layer] or layer == 0 and distance <= 0):
        raise _InputError(f"distance {distance} is not inside layer {layer}")
    v, w = data["vw_list"][layer] if layer > 0 else (1, data["r"])
    kz, th, n = (data[key][layer] for key in ("kz_list", "th_list", "n_list"))
    n_0, th_0 = data["n_list"][0], data["th_0"]
    Ef, Eb = v * np.exp(1j * kz * distance), w * np.exp(-1j * kz * distance)
    if data["pol"] == "s":
        norm = (n_0 * np.cos(th_0)).real
        poyn = (n * np.cos(th) * np.conj(Ef + Eb) * (Ef - Eb)).real / norm
        absor = (n * np.cos(th) * kz * abs(Ef + Eb) ** 2).imag / norm
        return {"poyn": poyn, "absor": absor, "Ex": 0, "Ey": Ef + Eb, "Ez": 0}
    norm = (n_0 * np.conj(np.cos(th_0))).real
    poyn = (n * np.conj(np.cos(th)) * (Ef + Eb) * np.conj(Ef - Eb)).real / norm
    absor = (n * np.conj(np.cos(th)) * (kz * abs(Ef - Eb) ** 2 - np.conj(kz) * abs(Ef + Eb) ** 2)).imag / norm
    return {"poyn": poyn, "absor": absor, "Ex": (Ef - Eb) * np.cos(th), "Ey": 0, "Ez": -(Ef + Eb) * np.sin(th)}


def find_in_structure(d_list, distance):
    """``[layer, depth in the layer]`` for finite thicknesses; layer -1 lies in front of the first one."""
    if np.isinf(sum(d_list)):
        raise ValueError("This function expects finite arguments")
    if distance < 0:
        return [-1, distance]
    layer = 0
    while layer < len(d_list) and distance >= d_list[layer]:
        distance -= d_list[layer]
        layer += 1
    return [layer, distance]


def find_in_structure_with_inf(d_list, distance):
    """``[layer, depth in the layer]`` for a list that starts and ends with ``inf``; 0 is the first interface."""
    if distance < 0:
        return [0, distance]
    layer, depth = find_in_structure(d_list[1:-1], distance)
    return [layer + 1, depth]


def layer_starts(d_list):
    """Position of the top of every medium: ``-inf, 0, d_1, d_1 + d_2, ...``"""
    return np.concatenate([[-np.inf, 0.0], np.cumsum(np.asarray(d_list, float)[1:-1])])


def absorp_in_each_layer(coh_tmm_data):
    """Absorbed fraction per medium: ``[R-like part before the stack, layers..., T]``; the sum is 1."""
    size = len(coh_tmm_data["d_list"])
    inside = [position_resolved(i, 0, coh_tmm_data)["poyn"] for i in range(2, size - 1)]
    entering = np.array([1, coh_tmm_data["power_entering"], *inside, coh_tmm_data["T"]][: size - 1] + [coh_tmm_data["T"]], float)
    return np.append(-np.diff(entering), entering[-1])


def _group_layers(n, d, c_list):
    """Byrnes' index tables between all layers, incoherent layers and coherent stacks."""
    nan, inf = np.nan, np.inf
    all_from_inc = [i for i, c in enumerate(c_list) if c == "i"]
    gaps = [(j, a, b) for j, (a, b) in enumerate(zip(all_from_inc, all_from_inc[1:])) if b > a + 1]
    stack_from_all, stack_from_inc = [nan] * len(c_list), [nan] * len(all_from_inc)
    for index, (j, a, b) in enumerate(gaps):
        stack_from_inc[j + 1] = index
        for layer in range(a + 1, b):
            stack_from_all[layer] = [index, layer - a]
    return {
        "stack_d_list": [[inf, *d[a + 1 : b].tolist(), inf] for _, a, b in gaps],
        "stack_n_list": [n[a : b + 1].tolist() for _, a, b in gaps],
        "all_from_inc": all_from_inc,
        "inc_from_all": [all_from_inc.index(i) if c == "i" else nan for i, c in enumerate(c_list)],
        "all_from_stack": [list(range(a, b + 1)) for _, a, b in gaps],
        "stack_from_all": stack_from_all,
        "inc_from_stack": [j for j, _, _ in gaps],
        "stack_from_inc": stack_from_inc[: len(all_from_inc)],
        "num_stacks": len(gaps),
        "num_inc_layers": len(all_from_inc),
        "num_layers": len(c_list),
    }


def inc_tmm(pol, n_list, d_list, c_list, th_0, lam_vac):
    """Stack with incoherent (``"i"``) and coherent (``"c"``) layers. All keys of Byrnes' ``inc_tmm``, plus the inputs."""
    if pol not in ("s", "p"):
        raise ValueError("Polarization must be 's' or 'p'")
    _warn_float32()
    if _not_vectorized(lam_vac, th_0):
        raise ValueError("This function is not vectorized; you need to run one calculation at a time (1 wavelength, 1 angle, etc.)")
    n, d = np.asarray(n_list, dtype=complex), np.asarray(d_list, dtype=float)
    if np.real_if_close(n[0] * np.sin(th_0)).imag != 0:
        raise ValueError("Error in n0 or th0!")
    _validate_inc(n, d, c_list)
    groups = _group_layers(n, d, c_list)
    th_list = _list_snell(n, th_0)
    stacks = [
        (stack_n, stack_d, th_list[layers[0]])
        for stack_n, stack_d, layers in zip(groups["stack_n_list"], groups["stack_d_list"], groups["all_from_stack"])
    ]
    forward = [coh_tmm(pol, *stack, lam_vac) for stack in stacks]
    backward = [coh_tmm_reverse(pol, *stack, lam_vac) for stack in stacks]
    flags = tuple(c == "i" for c in c_list[1:-1])
    if any(flags):
        R, T, V, W, F, B = (np.asarray(x, float) for x in _solve_incoherent(*_kernel_inputs(n, d, th_0, lam_vac), flags, pol))
    else:
        whole = forward[0] if forward else coh_tmm(pol, n_list, d_list, th_0, lam_vac)
        R, T, V, W, F, B = whole["R"], whole["T"], np.zeros(0), np.zeros(0), np.ones(1), np.zeros(1)
    entering = [1]
    for i, stack in enumerate(groups["stack_from_inc"][1:]):  # the interface or stack in front of incoherent layer i + 1
        if np.isnan(stack):
            a, b = groups["all_from_inc"][i], groups["all_from_inc"][i + 1]
            pair = pol, [n[a], n[b]], [np.inf, np.inf], th_list[a], lam_vac
            entering.append(F[i] * coh_tmm(*pair)["T"] - B[i] * coh_tmm_reverse(*pair)["T"])
        else:
            entering.append(F[i] * forward[stack]["T"] - B[i] * backward[stack]["power_entering"])
    return ByrnesResult(
        R=np.float64(R),
        T=np.float64(T),
        VW_list=np.array([[np.nan, np.nan], *zip(V, W), [T, 0]], float),
        coh_tmm_data_list=forward,
        coh_tmm_bdata_list=backward,
        stackFB_list=[[F[j], B[j]] for j in groups["inc_from_stack"]],
        power_entering_list=entering,
        **groups,
        pol=pol,
        n_list=np.asarray(n_list),
        d_list=d,
        c_list=list(c_list),
        th_0=th_0,
        lam_vac=lam_vac,
    )


def inc_absorp_in_each_layer(inc_data):
    """Absorbed fraction in every medium of an ``inc_tmm`` result, coherent layers included; the last entry is ``T``."""
    entering, absorbed = inc_data["power_entering_list"], []
    for i, stack in enumerate(inc_data["stack_from_inc"][1:]):
        if np.isnan(stack):
            absorbed.append(entering[i] - entering[i + 1])
            continue
        F, B = inc_data["stackFB_list"][stack]
        front, back = inc_data["coh_tmm_data_list"][stack], inc_data["coh_tmm_bdata_list"][stack]
        absorbed.append(entering[i] - (F * front["power_entering"] - B * back["T"]))
        absorbed.extend(F * absorp_in_each_layer(front)[1:-1] + B * absorp_in_each_layer(back)[-2:0:-1])
    return [*absorbed, inc_data["T"]]
