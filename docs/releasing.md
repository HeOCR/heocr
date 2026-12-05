# Release checklist

A heocr release goes out only with held-out figures for every set shown on the benchmark page. The page is updated in full together with the release, never in part.

## 1. Freeze and build the candidate

- [ ] Agree the candidate's change list with evaluation. Nothing else goes in.
- [ ] Freeze `main` on the candidate commit and build the wheel and sdist from it with the bundled models (`scripts/fetch_models.py`).
- [ ] Run the full test suite on Linux, macOS and Windows. Run `scripts/package_smoke.py --require-models` on a fresh install of the built wheel.
- [ ] Run the [local regression harness](release-regress.md) and the opt-in suite.

## 2. Register and read the candidate on every set

- [ ] Register the candidate wheel with evaluation (path and SHA-256) **for all benchmark sets at once**, not one set first.
- [ ] Start the held-out readings of all sets as soon as the candidate is built: unthrottled, or on cloud machines. Don't wait for one set's figures before starting the next.
- [ ] Evaluation reproduces every figure independently. If the candidate is worse than the last release on any set, the release owner decides before going on. A loss that ships is named in the changelog's known limits.

## 3. Release pull request

- [ ] Open a release PR that changes only the version (`src/heocr/__init__.py`, `pyproject.toml`) and docs: README, guide, `CHANGELOG.md`, and Hebrew and English notes in `docs/releases/X.Y.Z.md`.
- [ ] Build the release wheel from the PR head. Check that it differs from the registered candidate only in the version and the dist-info, and send evaluation its SHA-256 to compare with the registered build.

## 4. Tag and publish

Tag only when **all** figures on the benchmark page are reproduced for this candidate.

- [ ] Squash-merge the release PR on green CI. Check that the merge commit's tree equals the PR head's tree and that its parent is the frozen commit.
- [ ] Push the annotated tag `vX.Y.Z` on the merge commit. The Publish workflow builds, smoke-tests and uploads to TestPyPI, then PyPI (Trusted Publishing).
- [ ] Check that the PyPI files equal the workflow's artifacts by SHA-256, and that the wheel's member files equal the release wheel's. Send evaluation the PyPI wheel's SHA-256 for its second comparison.
- [ ] Install from PyPI in a fresh environment and run the package smoke test with `--require-models`.
- [ ] Create the GitHub release from `docs/releases/X.Y.Z.md` with the wheel and sdist attached.

## 5. With the release

- [ ] Update the benchmark page with the new version's rows on every set.
- [ ] Tell the desktop app's maintainers the version and wheel SHA-256 for their build.
