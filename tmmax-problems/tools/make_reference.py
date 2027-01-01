"""Write the reference solutions: ``python tools/make_reference.py [--starts 1000] [name ...]`` (double precision, fixed seed)."""

import argparse
import json
import pathlib

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from tmmax_problems import PROBLEMS, loss, random_losses, to_params, to_thickness

import tmmax

OUT = pathlib.Path(__file__).resolve().parents[1] / "src" / "tmmax_problems" / "reference"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=[])
    parser.add_argument("--starts", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    for name in args.names or PROBLEMS:
        problem = PROBLEMS[name]()
        both = jax.jit(lambda x: jax.value_and_grad(loss)(x, problem))
        solve = lambda x0: minimize(
            lambda x: tuple(np.asarray(v, float) for v in both(jnp.asarray(x))),
            np.asarray(x0),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, 1)] * problem.n_params,
            options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-12},
        )
        starts = np.random.default_rng(args.seed).uniform(size=(args.starts, problem.n_params))
        solutions = []
        if name == "bragg_mirror":
            index = np.array([float(problem.template.materials[i].n) for i in np.asarray(problem.template.layout[1:-1])])
            d = 2 / (1 / 500e-9 + 1 / 600e-9) / 4 / index
            solutions.append(
                {
                    "kind": "analytic",
                    "thickness_m": d.tolist(),
                    "loss": float(loss(to_params(problem, d), problem)),
                    "source": "quarter waves at the centre of the band in frequency",
                }
            )
            starts[0] = np.asarray(to_params(problem, d))
        best = min((solve(x) for x in starts), key=lambda r: r.fun)
        solutions.append(
            {
                "kind": "best_known",
                "thickness_m": np.asarray(to_thickness(problem, best.x)).tolist(),
                "loss": float(best.fun),
                "source": f"L-BFGS-B from {args.starts} starts",
            }
        )
        record = {
            "problem": name,
            "tmmax": tmmax.__version__,
            "jax": jax.__version__,
            "seed": args.seed,
            "n_starts": args.starts,
            "median_random_loss": float(jnp.median(random_losses(problem, jax.random.key(0), 1000))),
            "solutions": solutions,
        }
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(name, [s["loss"] for s in solutions], "random:", record["median_random_loss"], flush=True)


if __name__ == "__main__":
    main()
