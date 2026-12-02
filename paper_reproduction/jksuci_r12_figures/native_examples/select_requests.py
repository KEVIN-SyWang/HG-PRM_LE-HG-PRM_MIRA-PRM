"""Verify and extract two matched Native requests from the frozen R3.1 archive."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from geometry import check_path


METHODS = ("Original", "Revised", "GuideGrid")
FAMILIES = ("maze", "rooms")
PHASES = ("query_ns", "fallback_ns", "postprocess_ns", "validation_ns")
EXPECTED_STATES = {
    "Original": ("failure", "0", "0"), "Revised": ("guide", "1", "0"), "GuideGrid": ("guide", "1", "0")
}
KEYS = ("map_id", "mission_id", "seed", "q")
LOCK_KEYS = ("execution_id", "source_hash", "config_hash", "input_hash")
INVARIANT = (
    "family", "map_hash", "route_hash", "cache_phase", "start", "goal", "declared", "valid", "source",
    "graph_success", "fallback_attempts", "added", "nodes", "length", "diagnostic_reason", "path",
)
MEMBERS = ("raw/inputs.json", "raw/execution_lock.json", "raw/segments.csv", "raw/runs.csv")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(archive, name):
    with archive.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))


def key(row):
    return (row["map_id"], *(int(row[field]) for field in KEYS[1:]))


def select(archive_path):
    with ZipFile(archive_path) as archive:
        manifest = dict(
            (name, digest)
            for digest, name in (line.split("  ", 1) for line in archive.read("SHA256SUMS.txt").decode().splitlines())
        )
        hashes = {name: sha(archive.read(name)) for name in MEMBERS}
        require(all(hashes[name] == manifest[name] for name in MEMBERS), "Frozen archive member hash mismatch")
        lock = json.loads(archive.read("raw/execution_lock.json"))
        cases = json.loads(archive.read("raw/inputs.json"))
        segments = read_csv(archive, "raw/segments.csv")
        runs = read_csv(archive, "raw/runs.csv")

    require(lock["config"]["version"] == "R3.1" and lock["config"]["batches"] == 3, "Unexpected archive version")
    require(lock["input_hash"] == hashes["raw/inputs.json"], "Unexpected locked input digest")
    inputs = {}
    for case in cases:
        if case["suite"] != "native":
            continue
        for seed in case["seeds"]:
            case_key = (case["map_id"], case["mission_id"], seed)
            require(case_key not in inputs, f"Duplicate Native input {case_key}")
            inputs[case_key] = case
    require(len(inputs) == 144 and len({case["map_id"] for case in inputs.values()}) == 12, "Unexpected Native input counts")

    selected_methods = [
        row for row in segments if row["suite"] == "native" and row["algorithm"] in METHODS
    ]
    grouped = defaultdict(list)
    by_run = defaultdict(list)
    for row in selected_methods:
        grouped[key(row)].append(row)
        by_run[row["run_id"]].append(row)
    require(len(grouped) == 864 and len(selected_methods) == 864 * 3 * 3, "Unexpected Native matched set size")
    require(len({row["row_id"] for row in selected_methods}) == len(selected_methods), "Nonunique archive leg IDs")

    run_lookup = {row["run_id"]: row for row in runs}
    require(len(run_lookup) == len(runs), "Nonunique archive run IDs")
    for run_id, stream in by_run.items():
        run = run_lookup[run_id]
        ordered = sorted(stream, key=lambda row: int(row["q"]))
        require([int(row["q"]) for row in ordered] == list(range(1, 7)), f"Incomplete recorded stream {run_id}")
        cum = sum(int(run[phase]) for phase in ("setup_ns", "prior_ns", "build_ns"))
        for row in ordered:
            require(all(row[field] == lock[field] for field in LOCK_KEYS), f"Lock identity mismatch: {row['row_id']}")
            require(all(row[field] == run[field] for field in (*KEYS[:-1], "batch", "algorithm")), "Run-to-leg join mismatch")
            phases = [int(row[name]) for name in PHASES]
            require(min(phases) >= 0, f"Negative recorded phase: {row['row_id']}")
            cum += sum(phases)
            require(cum == int(row["cumulative_wall_ns"]), "Exclusive phases do not reconcile to cumulative charge")
        require(cum == int(run["total_wall_ns"]), "Exclusive phases do not reconcile to total charge")

    eligible = defaultdict(list)
    rescue_sources = Counter()
    for request_key, rows in grouped.items():
        case = inputs[request_key[:-1]]
        q = request_key[-1]
        directed = (case["route"][q - 1], case["route"][q])
        expected_route_hash = sha(json.dumps(case["route"], separators=(",", ":"), sort_keys=True).encode())
        for row in rows:
            require(row["family"] == case["family"] and row["map_hash"] == case["map_hash"]
                    and row["route_hash"] == expected_route_hash, f"Wrong map or route identity at {request_key}")
            require(tuple(json.loads(row[name]) for name in ("start", "goal")) == directed,
                    f"Wrong directed request at {request_key}")
        methods = {}
        for name in METHODS:
            batch = sorted((row for row in rows if row["algorithm"] == name), key=lambda row: int(row["batch"]))
            require([row["batch"] for row in batch] == ["0", "1", "2"], f"Missing or duplicate batch at {request_key}, {name}")
            require(all(all(rep[field] == batch[0][field] for field in INVARIANT) for rep in batch[1:]),
                    f"Structure differs across timing batches at {request_key}, {name}")
            methods[name] = batch[0]
        if methods["Revised"]["source"] == "guide":
            rescue_sources[case["family"]] += 1
        matches = all(
            tuple(methods[name][field] for field in ("source", "valid", "graph_success")) == EXPECTED_STATES[name]
            for name in METHODS
        )
        if matches:
            eligible[case["family"]].append(request_key)

    selected = []
    export_rows = []
    for family in FAMILIES:
        chosen = min(eligible[family])
        case = inputs[chosen[:-1]]
        selected.append({
            **dict(zip(KEYS, chosen)),
            "family": family,
            "map_hash": case["map_hash"],
            "grid": case["grid"],
            "route": case["route"],
        })
        export_rows.extend(sorted(grouped[chosen], key=lambda row: (METHODS.index(row["algorithm"]), int(row["batch"]))))
    checks = {
        "archive_sha256": sha(archive_path.read_bytes()),
        "verified_members": hashes,
        "execution_id": lock["execution_id"],
        "maps": 12,
        "matched_physical_requests": len(grouped),
        "verified_batch_rows": len(selected_methods),
        "verified_stream_batches": len(by_run),
        "structure_fields": INVARIANT,
        "hybrid_guide_delivery_by_family": dict(sorted(rescue_sources.items())),
        "eligible_request_count_by_family": {family: len(candidates) for family, candidates in sorted(eligible.items())},
        "selection_order": list(KEYS),
        "selection_states_by_method": EXPECTED_STATES,
        "selection": [{field: case[field] for field in ("family", *KEYS)} for case in selected],
    }
    return selected, export_rows, checks


def validate_selected(cases, archive_rows):
    require([case["family"] for case in cases] == list(FAMILIES), "Expected one maze and one rooms case")
    require(len(archive_rows) == len(FAMILIES) * len(METHODS) * 3, "Unexpected stand-alone source row count")
    summary = []
    for case in cases:
        request_key = key(case)
        grid = np.array(case["grid"], dtype=np.uint8)
        require(sha(str(grid.shape).encode() + grid.tobytes()) == case["map_hash"], "Grid identity mismatch")
        q = case["q"]
        start, goal = case["route"][q - 1:q + 1]
        arms = {}
        for name in METHODS:
            rows = [row for row in archive_rows if row["algorithm"] == name and key(row) == request_key]
            require(sorted(int(row["batch"]) for row in rows) == [0, 1, 2], f"Wrong batch set in {name}")
            row = rows[0]
            require(all(all(rep[field] == row[field] for field in INVARIANT) for rep in rows[1:]), "Inconsistent case batch")
            require(tuple(json.loads(row[field]) for field in ("start", "goal")) == (start, goal), "Directed endpoints differ")
            require(row["map_hash"] == case["map_hash"], "Row and plotted map differ")
            require(tuple(row[field] for field in ("source", "valid", "graph_success")) == EXPECTED_STATES[name],
                    "Changed source or validation result")
            path = json.loads(row["path"])
            accepted = check_path(grid, path, start, goal)
            require(accepted == bool(int(row["valid"])), "Independent geometry disagreement")
            if accepted:
                length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
                require(math.isclose(length, float(row["length"]), rel_tol=1e-10, abs_tol=1e-8), "Path-length disagreement")
            else:
                require(path is None and row["length"] == "", "Expected native failure to retain missing path and length")
            phase_sums = [sum(int(rep[field]) for rep in rows) for field in PHASES]
            require(min(phase_sums) >= 0 and sum(phase_sums) > 0, "Invalid charged on-request cost")
            arms[name] = {
                "source": row["source"],
                "path": path,
                "length_grid_units": float(row["length"]) if accepted else None,
                "phase_mean_ms": [value / 3e6 for value in phase_sums],
                "total_mean_ms": sum(phase_sums) / 3e6,
                "row_ids": [rep["row_id"] for rep in rows],
            }
        require(arms["Revised"]["path"] == arms["GuideGrid"]["path"], "Guide paths differ; use distinct path traces")
        summary.append({**case, "start": start, "goal": goal, "arms": arms})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases, rows, checks = select(args.archive)
    validate_selected(cases, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "case_inputs.json").write_text(json.dumps(cases, separators=(",", ":")) + "\n", encoding="utf-8")
    (args.out / "source_audit.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    with (args.out / "case_rows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
