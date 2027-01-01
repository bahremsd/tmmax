# tmmax: guide for coding agents

tmmax computes reflection, transmission, fields and everything that follows from them for planar thin films, in JAX.

**Do you only want to use tmmax for a simulation?** Then stop here and read [tmmax/.agents/skills/tmmax/SKILL.md](tmmax/.agents/skills/tmmax/SKILL.md).
An installed package prints the same text with `tmmax guide`. The rest of this file is for changes to the library itself.

## Setup and checks

```bash
pip install -e . --group dev            # Python 3.11 or newer; an old pip: pip install -e ".[dev,test]"
pytest -n auto                          # fast tests, single precision
JAX_ENABLE_X64=1 pytest -n auto         # the same in double precision
pytest tests/test_spectrum.py           # one file while you work
ruff check . && ruff format --check . && lint-imports && mypy tmmax
```

Run the tests of the part that you changed in both precisions, and the last line, before you call a change finished. `pytest -m slow` holds the long tests.
Some bit-exact golden tests were recorded on one processor and can fail on another one without an error in the code: compare with the untouched branch first.

## Where things are

- `tmmax/core/` (kernels) → `materials/`, `stack/`, `spectra/` → `io/`, `validate.py` → `api.py` (`make_stack`, `spectrum`) → the applications (`fields`, `pv`,
  `fit`, `design`, `color`, ...) → `plot/`, `cli/`. A module imports only from layers below it. The order is in `pyproject.toml` and `lint-imports` checks it.
- `tmmax/experimental/`: works and is tested, but names may change.
- Version 1.0, frozen: `tmm.py angle.py wavevector.py fresnel.py reflect_transmit.py cascaded_matmul.py data.py analysis.py plots.py`.
- `docs/source/`: the documentation. `dev/numerical_contract.rst` and `dev/extension_contract.rst` hold the rules for numbers and for new modules,
  `user_guide/feature_status.rst` lists what exists. Look there before you write something new.
- `tmmax/.agents/skills/tmmax/`: the guide for people and agents who use tmmax. `references/api.md` and `material_table.md` are generated:
  run `python tools/build_agent_docs.py` after a change of a public name, an argument or a first docstring line.

## Physics conventions

- Time factor e^{-iwt}, N = n + ik, and k > 0 absorbs. r_p = -r_s at normal incidence.
- Metres and radians. `xi = n0 sin(theta0)` is the conserved quantity. X-ray code (`experimental/xrr`) uses angstrom, short pulses use fs.
- Results have the shape `(n_angles, n_wavelengths)`. Layers count from 0. N layers have N + 2 media. `incoherent=True` means incoherent.

## Old code keeps working

- Public functions keep module path, name, argument names and order, defaults, return container, shapes and default dtype.
- The frozen modules give the same bits for the same input. Do not clean them up.
- New behaviour is a new function, or a keyword-only argument whose default keeps the old behaviour.
- Files in `tmmax/nk_data/` do not change. Better data is a new material with its source.

## Style

- Pure functions, arrays in and arrays out. Data types are immutable pytrees: numbers are leaves, choices are static fields.
- `jit`, `vmap` and `grad` work on new code: no Python branches on traced values, no large arrays in closures of compiled functions, no hard-coded `float32`.
- Files, network, plots and warnings only at the edges. Randomness takes a `key`.
- One implementation per idea. Look for a helper before you write one. Prefer short code, and comments that say why.
- Public functions have a docstring that names units and shapes. Every Python block in the documentation runs as a test.

## Tests

- Expected values come from an independent source: an analytic limit, Byrnes `tmm`, pyElli, PyMoosh, refnx, `tests/oracle/` or published numbers. Never from the
  code under test.
- Never edit golden data (`tests/golden/data/`, `tests/golden/manifest.json`), never loosen a tolerance, never delete or skip a test to get a green run.
- A changed result needs an independent reference and an entry under "Changed results" in `CHANGELOG.md` with the numbers before and after.

## Commits

One subject per commit. Add a line to `CHANGELOG.md` for everything that a user can notice. Say in the pull request what you did not check.
Releases, tags and uploads belong to the maintainer: `RELEASING.md`.
