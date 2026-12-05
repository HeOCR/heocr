# Releasing heocr

A heocr release goes out with figures on every held-out set of the [benchmark page](https://heocr.org/en/benchmarks.html), published together with the release.

## Release pull request

- [ ] Open a release PR that changes only the version (`src/heocr/__init__.py`, `pyproject.toml`) and docs: README, guide, `CHANGELOG.md`, and Hebrew and English notes in `docs/releases/X.Y.Z.md`.
- [ ] Run the full test suite on Linux, macOS and Windows, and `scripts/package_smoke.py --require-models` on a fresh install of a wheel built with the bundled models (`scripts/fetch_models.py`).
- [ ] Squash-merge the release PR on green CI. Check that the merge commit's tree equals the PR head's tree.

## Publish

- [ ] Push the annotated tag `vX.Y.Z` on the merge commit. The Publish workflow builds and smoke-tests the distributions, then uploads them to TestPyPI and PyPI (Trusted Publishing).
- [ ] Check that the files on PyPI equal the workflow's artifacts by SHA-256.
- [ ] Install from PyPI in a fresh environment and run `scripts/package_smoke.py --require-models`.
- [ ] Create the GitHub release from `docs/releases/X.Y.Z.md`, with the wheel and sdist attached.
