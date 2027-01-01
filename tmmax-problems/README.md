# tmmax-problems

Four standard problems for the design of optical coatings, as differentiable functions with reference solutions. For people who compare optimizers.

| Name | Layers | Goal |
|---|---|---|
| `bragg_mirror` | 20 | highest mean reflectance from 500 to 600 nm |
| `ar_coating_glass` | 4 | lowest mean reflectance from 400 to 700 nm at 0 and 30 degrees |
| `notch_filter` | 30 | T below 0.01 from 530 to 570 nm and above 0.9 elsewhere |
| `pv_ar_coating` | 2 | least photocurrent lost by reflection on silicon |

```python
import jax
from tmmax_problems import PROBLEMS, init_params, loss, metrics

problem = PROBLEMS["ar_coating_glass"]()
x = init_params(problem, jax.random.key(0))  # one number between 0 and 1 per layer
value, gradient = jax.value_and_grad(loss)(x, problem)
print(metrics(x, problem))
```

Use double precision: `jax.config.update("jax_enable_x64", True)`.

## Scoring

- Count evaluations of the loss and of its gradient separately. `problem.eval_budget` proposes a limit for the sum.
- Report `regret(value, problem, median_random=...)`: 0 is the best known solution, 1 a typical random coating. The median for 1000 random coatings is stored in
  `reference/<name>.json`. A negative number is a new record; please send it.
- Repeat with at least 10 seeds and show the median and the spread.

All problems but the solar cell use constant indices, so any other program can check the numbers. `python tools/make_reference.py --starts 1000` computes the references
again. The stored designs come from 60 starts; 1000 starts on a cluster end at the same four designs (losses equal to 1e-13, thicknesses to 1e-4 nm).

## Add a problem

Write one function in `problems.py` that returns a `BenchmarkProblem`, add it to `PROBLEMS`, run `tools/make_reference.py <name>`, and add a row to the table. The loss must be
pure and finite everywhere between the limits.

`tmmax_problems.invrs` wraps a problem in the shape of a challenge of [invrs-gym](https://github.com/invrs-io/gym); it is experimental.

## Cite

Please cite the software paper of tmmax, [doi:10.21105/joss.09088](https://doi.org/10.21105/joss.09088).
