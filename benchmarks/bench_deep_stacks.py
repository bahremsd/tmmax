"""Very deep stacks: ``combine="scan"`` against ``combine="associative"`` (PERF-07). ``python benchmarks/bench_deep_stacks.py --out results.json``.

The scan joins one layer after the other. Joining neighbours in pairs needs log2(N) steps instead of N, but more work and memory in total: a graphics card gains,
a processor does not. ``spread`` is the largest difference between the two.
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

import jax
import jax.numpy as jnp
import numpy as np
from _harness import environment, measure

from tmmax.core import coherent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[100, 1000, 10000])
    args = parser.parse_args()
    rows = []
    for n in args.layers:
        for n_wl in (1, 100):
            rng = np.random.default_rng(0)
            nk = jnp.asarray(np.broadcast_to(np.concatenate([[1.0], rng.choice([1.45, 2.3], n), [1.5]]), (n_wl, n + 2)) + 0j)
            d, wl, xi = jnp.asarray(rng.uniform(5e-8, 2e-7, n)), jnp.linspace(5e-7, 7e-7, n_wl), jnp.zeros((1, n_wl))
            values = {}
            for combine in ("scan", "associative"):
                R = lambda d, combine=combine: coherent(nk, d, wl, xi, combine=combine).R
                values[combine] = R(d)
                for task, fn in (("forward", R), ("gradient", jax.grad(lambda d, R=R: jnp.sum(R(d))))):
                    row = {"group": task, "engine": combine, "layers": n, "wavelengths": n_wl, **measure(fn, d)}
                    row["spread"] = float(jnp.abs(values[combine] - values["scan"]).max())
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"environment": environment(), "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
