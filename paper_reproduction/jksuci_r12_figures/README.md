# MIRA-PRM figure reproduction

These scripts reproduce four figures from the R12 fixed-route evaluation.
They read the frozen R3.1
records and perform descriptive checks and plotting. The earlier planner
and its experiment scripts are separate parts of this repository.

| Manuscript figure | Code |
| --- | --- |
| Fig. 13, Native same-request paths and charges | `native_examples/select_requests.py`, `native_examples/render.py` |
| Fig. 14, Native within-stream guide use and paired effects | `native_rescue/render.py` |
| Fig. S19, request charges by delivery source | `timing_variability/render.py` |
| Fig. S20, within-stream technical timing ranges | `timing_variability/render.py` |

## Inputs

Use an authorized copy of the original **R3.1 verification archive**
(`ESM_1.zip`) from the corresponding authors. This ZIP and the later
supplementary PDF named `ESM_1.pdf` are different files. The expected
SHA-256 of the original ZIP is
`98e3beba70f20f999deefaf0c640be870d51a7e2af042ee9d263d5fc03b7a157`.
Keep the verification archive and generated tables, paths and figures in a
private working directory. This directory distributes code, documentation
and dependency pins.

The examples read the directed route, binary occupancy grid, recorded
validated path and integer phase times. They use a standalone exact
closed-square geometry checker based on rational slab intersections.
The checker implements the same geometric predicate as the verification
archive without importing its geometry code. The scripts also verify source
member hashes and match map, mission, seed, method and request identities.

## Run

Use Python 3.12, Arial, and Poppler's `pdftops` on PATH. Install the pinned
plotting dependencies with `python -m pip install -r requirements.txt`.
From this directory in PowerShell, set the paths to the authorized archive
and a new private output directory.

```powershell
$archive = '<path to original ESM_1.zip>'
$out = '<path to private output directory>'
python -B native_examples/select_requests.py --archive "$archive" --out "$out/example_rows"
python -B native_examples/render.py --data "$out/example_rows" --out "$out/examples"
python -B native_rescue/render.py --archive "$archive" --out "$out/rescue"
python -B timing_variability/render.py --archive "$archive" --data "$out/timing_rows" --out "$out/timing"
```

The saved rows and audit files identify the selected records and supply
the values for the generated PDF, EPS and PNG figures. Fig. 13 uses the
first qualifying rescue request after sorting by map, mission, seed and
request within each selected family. Fig. 14 uses the archived Native
GuideGrid common-success pairs. Fig. S19 averages the three batches inside
each physical method-request before grouping by source. Fig. S20 reports
the maximum minus minimum total wall time among the same stream's three
technical batches. Failed requests remain in the request-cost analysis
at their observed charges.

See the repository's top-level `LICENSE` for licensing of these scripts.
