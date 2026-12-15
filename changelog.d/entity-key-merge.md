**Two names for one person with no page can be merged, and stay merged.**

### Added
- `gbrain facts merge-entity <from> <to>` joins two names whose facts were saved under separate keys because neither has a page ("Alice" and "Alice Example"). It previews by default; `--apply --backup <file>` writes the rows to a new file, then moves them in place with their ids, dates, provenance and trust. No fact is deleted, and exact duplicates are listed and kept.

### Fixed
- After a merge, `remember` and `recall` read the old name as the surviving one, so the split does not come back. Before, a name with no page always fell back to its own slug, and no recorded alias could change that. Names are still never joined on resemblance, and a live page or page alias with the old name wins.
