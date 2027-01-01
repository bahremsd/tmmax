"""The benchmark suite: ``python benchmarks/suite.py --out benchmarks/results/<name>.json [--quick] [--x64]``.

Every case is solved by ``tmmax.spectrum`` and by the kernel of version 1.0 with the same inputs. The largest error against a double-precision NumPy reference is
stored next to every time; a time without a correct result is worth nothing. Needs the folder ``tests`` of the repository for the reference.
"""

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True)
parser.add_argument("--quick", action="store_true", help="few cases, for a test on every change")
parser.add_argument("--large", action="store_true", help="also 400 layers on 100 x 1000 points (4 GB)")
parser.add_argument("--x64", action="store_true")
options = parser.parse_args()

import jax

if options.x64:
    jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from _harness import environment, measure, steady_state

import tmmax
from tests.oracle.smatrix_np import rt_coherent
from tmmax import batch, fields
from tmmax.data import create_data, material_distribution_to_set
from tmmax.tmm import tmm, vectorized_coh_tmm

LAYERS = (2, 10, 50, 100) if options.quick else (2, 10, 50, 100, 400)
GRIDS = ((1, 200), (20, 20)) if options.quick else ((1, 200), (20, 20), (100, 100), (100, 1000))
rows = []


def record(**row):
    rows.append(row)
    print(json.dumps(row), flush=True)


def case(n_layers, n_angles, n_wl):
    rng = np.random.default_rng(n_layers)
    names = ["Air", *rng.choice(["SiO2", "TiO2", "Y2O3", "MgF2"], n_layers), "SiO2"]
    d = rng.uniform(50e-9, 200e-9, n_layers)
    return names, d, np.linspace(500e-9, 1000e-9, n_wl), np.linspace(0, 1.2, n_angles)


def error(names, d, wl, angles, R, T):
    nk = np.stack([np.asarray(tmmax.nk(tmmax.io.load_builtin(n), wl), complex) for n in names])
    _, _, *exact = (None, None, *rt_coherent(nk, np.asarray(d, float), np.asarray(wl, float), angles, "s"))
    return max(float(np.abs(np.asarray(a) - b).max()) for a, b in zip((R, T), exact))


def forward():
    for n in LAYERS:
        for n_angles, n_wl in GRIDS:
            if n * n_angles * n_wl > 1.1e7 and not options.large:
                continue
            names, d, wl, angles = case(n, n_angles, n_wl)
            stack = tmmax.tabulate(tmmax.make_stack(names, d), wl)
            wl, angles, d = jnp.asarray(wl), jnp.asarray(angles), stack.thickness
            new = lambda d: tmmax.spectrum(stack.with_thickness(d), wl, angles)[:2]
            materials, layout = material_distribution_to_set(names)
            data, s_pol = create_data(materials), jnp.array([False])
            old = lambda d: tuple(x[0] if x.ndim == 3 else x for x in vectorized_coh_tmm(data, layout, d, wl, angles, s_pol))
            for engine, fn in (("spectrum", new), ("tmm 1.0 kernel", old)):
                out = measure(fn, d)
                record(group="forward", engine=engine, layers=n, angles=n_angles, wavelengths=n_wl, max_error=error(names, d, np.asarray(wl), np.asarray(angles), *fn(d)), **out)
                if (n_angles, n_wl) == (20, 20):
                    record(group="gradient", engine=engine, layers=n, angles=n_angles, wavelengths=n_wl, **measure(jax.grad(lambda d: fn(d)[0].sum()), d))


def overhead():
    """What a user waits for, with everything around the kernel."""
    names, d, wl, angles = case(10, 20, 20)
    stack = tmmax.make_stack(names, d)
    ready = tmmax.tabulate(stack, wl)
    d_jax, wl_jax, angles_jax = jnp.asarray(d), jnp.asarray(wl), jnp.asarray(angles)
    for engine, fn in (
        ("tmm()", lambda: tmm(names, d_jax, wl_jax, angles_jax)),
        ("make_stack + spectrum", lambda: tmmax.spectrum(tmmax.make_stack(names, d), wl, angles)),
        ("spectrum", lambda: tmmax.spectrum(stack, wl_jax, angles_jax)),
        ("spectrum, tabulated", lambda: tmmax.spectrum(ready, wl_jax, angles_jax)),
    ):
        record(group="one call", engine=engine, layers=10, angles=20, wavelengths=20, **steady_state(fn))


def others():
    names, d, wl, angles = case(10, 1, 200)
    stack = tmmax.tabulate(tmmax.make_stack(names, d), wl)
    wl = jnp.asarray(wl)
    thick = tmmax.tabulate(tmmax.make_stack([*names, "Air"], [*d, 1e-3], incoherent=[*[False] * 10, True]), wl)
    record(group="other", engine="incoherent substrate", layers=11, angles=1, wavelengths=200, **measure(lambda d: tmmax.spectrum(thick.with_thickness(d), wl).R, thick.thickness))
    record(group="other", engine="absorption per layer", layers=10, angles=1, wavelengths=200, **measure(lambda d: fields.layer_absorption(stack.with_thickness(d), wl).A, stack.thickness))
    n = 200 if options.quick else 5000
    many = stack.thickness * jnp.asarray(np.random.default_rng(0).uniform(0.9, 1.1, (n, 10)))
    record(group="other", engine=f"{n} stacks with vmap", layers=10, angles=1, wavelengths=200, **measure(jax.vmap(lambda d: tmmax.spectrum(stack.with_thickness(d), wl).R), many))
    mixed = batch.random_stacks(jax.random.key(0), n_stacks=n, n_layers=(2, 12), materials=[tmmax.materials.constant(x) for x in (1.45, 1.8, 2.3)], thickness_range=(1e-8, 2e-7))
    record(group="other", engine=f"{n} random designs", layers=12, angles=1, wavelengths=200, **steady_state(lambda: batch.spectrum_batch(mixed, wl, chunk_size=1000).R, repeats=5))


def remat():
    from tmmax.core import coherent

    for n in (100, 400):
        nk = jnp.full((200, n + 2), 1.5 + 0.01j).at[:, ::2].set(2.0)
        wl, xi = jnp.linspace(4e-7, 8e-7, 200), jnp.zeros((1, 200))
        for flag in (False, True):
            f = jax.grad(lambda d: coherent(nk, d, wl, xi, remat=flag).R.sum())
            record(group="remat", engine=f"remat={flag}", layers=n, angles=1, wavelengths=200, **measure(f, jnp.full(n, 1e-7)))


if __name__ == "__main__":
    start = time.time()
    forward()
    overhead()
    others()
    remat()
    out = pathlib.Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"environment": environment(), "seconds": time.time() - start, "rows": rows}, indent=1) + "\n")
    worst = max(r["max_error"] for r in rows if "max_error" in r and r["engine"] == "spectrum")
    print("largest error of spectrum:", worst)
    sys.exit(worst > (1e-9 if options.x64 else 1e-3))
