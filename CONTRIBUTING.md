# Contributing to tmmax

Thanks for helping. Bug reports, accuracy reports, material requests, documentation
fixes and code are all welcome. The issue forms in `.github/ISSUE_TEMPLATE/` ask for
the details a maintainer needs, including the output of `tmmax.show_versions()` for
bug and accuracy reports.

## Development setup

```bash
git clone https://github.com/bahremsd/tmmax.git
cd tmmax
python -m venv .venv
source .venv/bin/activate     # On Windows use: .venv\Scripts\activate
pip install -e . --group dev
```

Python 3.11 or newer is needed. `dev` holds the test tools (pytest, hypothesis, the Byrnes `tmm` reference package, SciPy, optax) and the lint
tools (ruff, mypy, pre-commit, import-linter). An old `pip` without dependency groups can use the extras: `pip install -e ".[dev,test]"`.

## Running the tests

Install the project with the test extra, then run pytest from the repository root:

```bash
pip install -e ".[test]"
pytest
```

The default run excludes the benchmarks, the `slow` tests and anything needing
network, notebooks or a GPU. The tests never write into the packaged `tmmax/`
directory: anything that needs a materials database uses the `nk_db` fixture
(a private copy under `tmp_path`), and a session guard fails the run if
`tmmax/nk_data` changes. After a run, `git status --porcelain` must be empty.

```bash
# Only the tests marked slow (also run as a separate CI step)
pytest -m slow

# The long benchmarks (about 30 minutes; not collected by the default run)
pytest benchmarks/

# 64-bit run
JAX_ENABLE_X64=1 pytest
```

### Markers

| marker | meaning |
|---|---|
| `slow` | takes more than about 10 s; run in the separate slow CI step |
| `golden_exact` | golden comparison under the T1 bit-identical tier |
| `golden_tol` | golden comparison under a tolerance tier (T2/T3) |
| `x64` | needs `JAX_ENABLE_X64=1` |
| `network` | needs internet access |
| `notebooks` | runs notebooks |
| `gpu` | needs a GPU |
| `golden` | comparison against the frozen master outputs |
| `known_bug` | a golden case that is wrong today, compared to its reference |

Markers are registered in `pyproject.toml`; `--strict-markers` makes a typo fail.

### Testing the built wheel

The source-tree run can hide packaging mistakes, because `import tmmax` finds the
source folder. To test what users install, build the wheel and run the same tests
from outside the repository against a fresh virtual environment:

```bash
python -m build --wheel
python tools/check_wheel_contents.py dist/*.whl
python -m venv /tmp/tmmax-wheel-venv
/tmp/tmmax-wheel-venv/bin/python -m pip install "$(ls dist/*.whl)[test]"
cd /tmp
TMMAX_TEST_INSTALLED=1 /tmp/tmmax-wheel-venv/bin/python -P -m pytest \
    -p no:cacheprovider /path/to/tmmax/tests
```

The `[test]` extra installs pytest into the fresh environment, and `-P` keeps the
current folder off `sys.path` so the tests really import the installed wheel.

`tools/check_wheel_contents.py` proves the wheel ships exactly the expected
materials and no `dummy_material`, `tests/` or `__pycache__` entry.

## Linting and formatting

```bash
ruff check .
ruff format .
lint-imports          # the package layers
mypy tmmax
pre-commit install    # optional: run ruff before every commit
```

## Golden data

The golden files under `tests/golden/` are the frozen master outputs. Never edit them,
delete them or loosen a tolerance to make a test pass. A golden case is re-recorded
only with `tools/regen_golden.py`, only by the maintainer, and only with a written
reason in the pull request. A bug fix that changes a golden result also needs a golden
case flipped from `known_bug` to `fixed_in`, an independent reference and a CHANGELOG
"Changed results" entry with before and after numbers.

## Backward compatibility

Read the [compatibility and deprecation policy](https://tmmax.readthedocs.io/en/latest/policy.html)
before changing a public name or a default. Existing public functions keep their module
path, name, argument names and order, defaults, return container, shapes and default
dtype. New behaviour arrives as a new function or a new keyword-only argument whose
default keeps the old behaviour. The machine form of the policy is the snapshot
`tests/api/public_api_v1.json`; do not edit it by hand without a `planned_relaxations`
entry and a CHANGELOG line in the same pull request.

## Known-issues page hand-over rule

Every bug-fix pull request edits its row on the "Known issues and affected versions"
page (`docs/source/known_issues.rst`): set "Fixed in" to the released version and add a
CHANGELOG link, in the same pull request as the fix.

The notice about 1.1.4 at the top of `README.md` and `README.rst` is removed in the release after 2.0.0.
