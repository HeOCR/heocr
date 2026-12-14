# Changelog fragments

Each pull request adds its entry for `CHANGELOG.md` as a file of its own here, instead of editing `CHANGELOG.md`.
Pull requests in parallel then never conflict over the Unreleased section.

- Name the file after the branch or the change, ending in `.md`, for example `scan-table-finder.md`.
- Write the entry as it should appear under `## Unreleased`: one Markdown list item, starting `- **Bold summary.**`.
- At release, `python scripts/collect_changelog.py` moves every fragment into the Unreleased section of
  `CHANGELOG.md` (oldest first, by the date each was first committed) and deletes the fragments.
  `--check` only reports what it would add.
