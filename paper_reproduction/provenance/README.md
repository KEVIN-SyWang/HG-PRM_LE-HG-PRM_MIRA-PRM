# Evidence Provenance

This directory records how the public experiment data can be checked without exposing private development archives.

## Public provenance files

- `raw_checksums.json`: SHA-256 hashes for the canonical raw result files;
- `current_source.sha256`: checksums for the source included in the reproducibility bundle;
- `run_metadata_paper.json`: environment and configuration metadata for the paper-profile run;
- `run_metadata_quick.json`: environment and configuration metadata for the engineering smoke run;
- `schema_aliases.json`: mappings from historical raw-data schema identifiers to the neutral names used by the current validators.

The public metadata retains the operating system, processor class, package
versions, and timing definitions needed to interpret performance results. The
local machine hostname is redacted because it is not analytically relevant.

Run the integrity check from `paper_reproduction/`:

```bash
python validate_results.py --check-original
```

The validator hashes the current raw files and compares them with `raw_checksums.json` before checking row counts and analysis outputs.

## Historical identifiers

Some immutable raw rows contain schema identifiers assigned when the experiments were executed. They are retained because changing them would alter the raw evidence hashes. `schema_aliases.json` normalizes those identifiers in memory during validation; it does not relabel the data on disk. These strings identify timing and clearance schemas, not public algorithm versions or manuscript revisions.

## Private development material

Historical source snapshots, obsolete release archives, development changelogs, and copied repository histories are not required to reproduce the public results and should not be committed. The repository `.gitignore` excludes the private frozen-source archive and its archive checksum while retaining the current-source and raw-data checksums.

New experiment campaigns should be written to a separate output directory so the supplied evidence remains unchanged.
