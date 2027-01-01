# Releasing tmmax

A release is one reviewed action: push a tag `vX.Y.Z`. `release.yml` then checks
that the tag, `tmmax.__version__`, the CHANGELOG heading and `CITATION.cff` all
name the same version, runs the full CI matrix, builds the sdist and wheel once,
tests the exact wheel, publishes to TestPyPI and PyPI with trusted publishing,
and creates the GitHub release. No API token is stored anywhere.

The version in `tmmax/__init__.py` is the single source of truth: flit reads it at
build time and the guard compares it with the tag. Between releases `master`
carries a development version such as `2.1.0.dev0`; the guard refuses to publish
any `.dev` version.

## One-time setup (owner, web UIs)

Do this once per package. The workflow file name and the environment names are
part of the PyPI trusted-publisher record, so renaming either silently stops
publishing until the publisher is re-registered.

1. PyPI: project `tmmax` -> Publishing -> add a GitHub trusted publisher with
   owner `bahremsd`, repository `tmmax`, workflow `release.yml`, environment
   `pypi`.
2. TestPyPI: the same with environment `testpypi`.
3. GitHub: repository Settings -> Environments -> create `pypi` and `testpypi`.
   Add a required reviewer to `pypi`; that is the final approval before the real
   upload.
4. Zenodo: enable the `bahremsd/tmmax` repository in the Zenodo GitHub settings.
   Every published GitHub release is then archived and gets a DOI.

No PyPI password, token or repository secret is needed.

## Before the release: gates

All of these must be green or explicitly updated before the version bump is
merged:

- the pinned-golden job (`golden-exact`) is green;
- the x64 job is green;
- the docs job is green;
- every `fixed_in` golden case has its "Changed results" entry in
  `CHANGELOG.md`;
- the known-issues page matches the current state;
- for a minor release whose results can change, a release candidate has been on
  PyPI for outside testers for about two weeks.

## Release checklist

1. **Bump the version on a pull request.**
   - `tmmax/__init__.py`: set `__version__ = "X.Y.Z"` (exact spelling; a
     pre-release is `2.1.0rc1`, not `2.1.0-rc1`).
   - `CHANGELOG.md`: turn `## [Unreleased]` into `## [X.Y.Z] - YYYY-MM-DD` (or
     add the new heading at the top and leave `Unreleased` empty).
   - `CITATION.cff`: set `version: "X.Y.Z"` and `date-released: YYYY-MM-DD`.
   - Run `python tools/check_release.py --no-tag` locally; it must print
     `ok: release metadata agrees`.
   - Open the PR, wait for CI, merge it.
2. **Tag the merge commit.**
   ```bash
   git switch master
   git pull --ff-only
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```
3. **Watch `release.yml`.** Approve the `pypi` environment when GitHub asks. The
   job order is guard -> ci -> build -> verify -> publish-testpypi -> publish-pypi
   -> github-release. A failure anywhere before PyPI leaves the tag unpublished;
   a failure after PyPI needs a new patch version (see below).
4. **Check PyPI.** The project page lists the sdist and wheel with the expected
   metadata, then in a fresh environment:
   ```bash
   python -m venv /tmp/tmmax-check
   /tmp/tmmax-check/bin/python -m pip install tmmax==X.Y.Z
   /tmp/tmmax-check/bin/python -c "import tmmax; print(tmmax.__version__)"
   ```
5. **Check the archive and the DOI.** Open the Zenodo record linked from the
   GitHub release, confirm the new version is archived, and put the version DOI
   in `CITATION.cff` / the README badge if the concept DOI is not the one that
   should be cited. `CITATION.cff` keeps `preferred-citation` = the JOSS article
   `10.21105/joss.09088`.
6. **Check the conda-forge bot PR** and merge it when the recipe update is
   correct.
7. **Start the next development cycle on master.** Set
   `tmmax/__init__.py` to the next `X.Y.Z.dev0`, open a PR, and merge it. Leave
   the released `## [X.Y.Z]` section in `CHANGELOG.md`; new entries go under
   `## [Unreleased]`. The metadata test skips while the version contains `.dev`.
8. **Announce** the release (GitHub Discussions, README badge/changelog link,
   Zenodo DOI).

## Dry run with `workflow_dispatch`

Use this before the first real release and after a change to `release.yml`:

1. On a throw-away branch, set a version that has never been uploaded, for
   example `2.1.0rc0`, add its `## [2.1.0rc0]` CHANGELOG section and the matching
   `CITATION.cff` `version` / `date-released`.
2. Push the branch, then run Actions -> release -> Run workflow on that branch.
   The guard runs with `--no-tag`, so only the CHANGELOG and CITATION checks
   apply. `publish-pypi` and `github-release` are skipped; the run stops after
   TestPyPI.
3. Check the package page on test.pypi.org and install it in a fresh venv:
   ```bash
   python -m venv /tmp/tmmax-testpypi
   /tmp/tmmax-testpypi/bin/python -m pip install \
     -i https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ \
     tmmax==2.1.0rc0
   ```
4. TestPyPI never accepts the same file twice. Bump the throw-away version
   (`rc0` -> `rc1` -> ...) for every new attempt, and never merge the throw-away
   version into master.

A deliberate wrong tag must stop at `guard`: on a fork, tag a commit `v9.9.9`
whose `__version__` is not `9.9.9`, push the tag, and confirm that the guard
fails with a tag-mismatch error before `ci`, `build` or any publish job starts.

## If a release is bad: yank and patch

PyPI never accepts the same filename twice, and a published version must keep
meaning the same code. Never try to re-upload a version.

1. **Yank, do not delete, the bad files** on PyPI: project -> Manage -> Releases
   -> the version -> Yank, with a short reason. Yanking hides the release from
   new installs but keeps existing pins working.
2. **Add a Known-issues row** with the version, what is wrong, who is affected
   and the fixed version. If results changed, add the "Changed results" entry
   required for the fix.
3. **Publish a patch version** `X.Y.(Z+1)` (or `X.Y.(Z+1)rc1` for a candidate)
   with the fix and the normal checklist above. The yanked version stays yanked
   forever; the patch is the upgrade path.
4. If `release.yml` failed **before** PyPI accepted the files, delete the GitHub
   release and the tag, fix the problem, and tag the corrected commit with the
   same version only if it was never published. Once PyPI has the files, go to
   step 3 instead.

## Zenodo and pre-releases (open item)

Zenodo creates a DOI for every **published** GitHub release once the integration
is enabled. Whether it also archives a GitHub pre-release (a tag whose release
was created with `--prerelease`, such as `2.1.0rc1`) is unverified. Check the
Zenodo record after the first release candidate and record the answer here:

- [ ] First `rc` checked: is it archived? (answer: _to be filled in_)

The repository keeps the concept DOI stable; version DOIs are added to the
release notes when Zenodo creates them.
