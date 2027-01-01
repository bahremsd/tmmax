"""tmmax, Byrnes tmm and, if installed, tmm_fast on the same coherent stack: ``python benchmarks/bench_competitors.py --out results.json``.

For one CPU thread set ``OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`` and use ``taskset -c 0``. All codes work in
double precision and must give the same numbers.
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from _harness import compile_time, environment, steady_state

import tmmax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 80, 200])
    parser.add_argument("--grid", type=int, nargs=2, default=[20, 50], metavar=("ANGLES", "WAVELENGTHS"))
    args = parser.parse_args()
    rows = []
    wl, th = np.linspace(500e-9, 1000e-9, args.grid[1]), np.linspace(0, 1.2, args.grid[0])
    for n in args.layers:
        rng = np.random.default_rng(n)
        index = np.concatenate([[1.0], rng.choice([1.45, 1.8, 2.3], n), [1.5]])
        d = rng.uniform(50e-9, 200e-9, n)
        stack = tmmax.tabulate(tmmax.make_stack(list(index), d), wl)
        seconds, run = compile_time(lambda d: tmmax.spectrum(stack.with_thickness(d), jnp.asarray(wl), jnp.asarray(th)).R, stack.thickness)
        reference = np.asarray(run(stack.thickness))
        rows.append({"engine": "tmmax", "layers": n, "compile_s": seconds, **steady_state(run, stack.thickness)})

        import tmm

        full = [np.inf, *d, np.inf]
        loop = lambda: np.array([[tmm.coh_tmm("s", list(index), full, t, w)["R"] for w in wl] for t in th])
        rows.append({"engine": "tmm", "layers": n, "max_difference": float(np.abs(loop() - reference).max()), **steady_state(loop, warmup=0, repeats=3)})
        try:
            import tmm_fast
        except ImportError:
            continue
        N, T = np.repeat(index[None, :, None], wl.size, 2).astype(complex), np.array([full])
        fast = lambda: np.asarray(tmm_fast.coh_tmm("s", N, T, th, wl)["R"])[0]
        rows.append({"engine": "tmm_fast", "layers": n, "max_difference": float(np.abs(fast() - reference).max()), **steady_state(fast)})
    for row in rows:
        print(json.dumps(row))
    pathlib.Path(args.out).write_text(json.dumps({"environment": environment(), "grid": args.grid, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
