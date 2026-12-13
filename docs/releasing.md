# Releasing heocr

A heocr release goes out with figures on every held-out set of the [benchmark page](https://heocr.org/en/benchmarks.html), published together with the release.

## Release pull request

- [ ] Open a release PR that changes only the version (`src/heocr/__init__.py`, `pyproject.toml`) and docs: README, guide, `CHANGELOG.md`, and Hebrew and English notes in `docs/releases/X.Y.Z.md`.
- [ ] Run the full test suite on Linux, macOS and Windows, and `scripts/package_smoke.py --require-models` on a fresh install of a wheel built with the bundled models in its companions (`scripts/fetch_models.py`, `scripts/build_companions.py`, then `pip install --find-links dist-companions`).
- [ ] If a bundled model changed, bump its companion's version in `heocr.models.COMPANIONS`, its `companions/<package>/pyproject.toml` and `__init__.py`, heocr's pin in `pyproject.toml`, and `companions/companions.lock.json` (the new version with `"wheel": null, "sdist": null`); `python scripts/companions_lock.py check` must pass. Minor for a file replaced or added, major for one removed or renamed. A new companion needs, before its first upload, its own GitHub environments `pypi-models-<kind>` and `testpypi-models-<kind>` (deployment policy: tags `v*`, as `pypi`), a matrix entry in both companion jobs of `publish.yml` (`companions_lock.py environments`, which `check` enforces), and a pending trusted publisher on PyPI and TestPyPI with that environment: PyPI refuses a pending publisher whose repository, workflow and environment another project already has. `heocr-models-modern` shares heocr's `pypi` and `testpypi`.
- [ ] Squash-merge the release PR on green CI. Check that the merge commit's tree equals the PR head's tree.

## Publish

- [ ] Push the annotated tag `vX.Y.Z` on the merge commit. The Publish workflow builds and smoke-tests heocr and its five companions, checks each companion already on PyPI against the lock, then uploads to TestPyPI and then PyPI (Trusted Publishing): on each, the new companions first, each in its own job and GitHub environment, then heocr.
- [ ] Check that the files on PyPI equal the workflow's artifacts by SHA-256; the `readback` job does this and writes the full `companions.lock.json` and `requirements-X.Y.Z.txt` (with `--hash` lines).
- [ ] If a companion was new, commit the read-back `companions.lock.json` to main.

### Companions ahead of heocr

Main must never pin a companion version PyPI does not have, or `pip install` from main fails. So a change that bumps or
adds a companion goes up first: push the tag `vmodels-<n>` (the next number) on the pull request's head. The Publish
workflow then builds and checks everything as for a release but uploads only the new companions, TestPyPI first, and
its read-back writes the lock with their files. Commit that lock to the pull request, then merge it. A new companion
needs its pending trusted publishers on PyPI and TestPyPI first.

PyPI and TestPyPI each allow only a few pending trusted publishers at once (3 in 2026-12). To publish some new
companions while the others wait for theirs, mark the others `"hold": true` in `companions/companions.lock.json`: they
are still built, checked and smoke-tested, but not uploaded, and the read-back skips them and keeps the hold. Remove the
hold, and push the next `vmodels-<n>`, once their publishers exist. A heocr release (`v<version>` tag) stops if any
companion is still held. So does CI on main (`companions_lock.py check --main`): a pull request that pins a
held companion merges only after that companion is published.

### A new model in a companion

A published companion version is never changed or uploaded again. A retrained model goes out as the companion's next
minor version (1.0.0 → 1.1.0):

1. In `heocr.models`, set the model's new `sha256`, `size` and `url`, and the companion's new version in `COMPANIONS`.
2. Set the same version in the companion's own `pyproject.toml`, in heocr's pin, and in `companions.lock.json` (files
   `null`). `scripts/companions_lock.py check` must pass.
3. Push the next `vmodels-<n>`, commit its read-back lock to the pull request, and merge it. The heocr release that
   follows pins the new version.
4. When an old version must be withdrawn (with its model's Hugging Face version), yank it on PyPI and TestPyPI. pip then
   no longer picks it, except for an exact `==` pin; delete it only if even exact pins must stop working.
- [ ] Install from PyPI in a fresh environment and run `scripts/package_smoke.py --require-models`.
- [ ] Create the GitHub release from `docs/releases/X.Y.Z.md`, with the wheel, the sdist and `requirements-X.Y.Z.txt` attached.
