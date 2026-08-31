from __future__ import annotations

"""Frozen  confirmation runner for internally held-out maps.

This runner deliberately does not read any  result file.  It regenerates
maps and missions from a frozen manifest, executes every registered Cartesian
key, appends one JSON object per result, and only then materializes a
canonically sorted CSV.  ``smoke`` is an engineering check; ``confirmation``
is the tractable internal holdout campaign; ``paper`` is a larger *available*
profile and is not claimed to have been executed merely because it exists.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


# Freeze common numerical libraries to one thread per worker.  These defaults
# are set before importing NumPy/SciPy through mira_prm on a spawned worker.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Some managed Windows hosts expose a read-only user font cache.  Keep the
# incidental Matplotlib cache local (and excluded from the source fingerprint).
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".test_mpl"))

from mira_prm.config import PlannerConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.holdout_maps import (
    HOLDOUT_FAMILIES,
    HOLDOUT_GENERATOR_VERSION,
    build_holdout_manifest,
    generate_holdout_map,
    holdout_map_hash,
)
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import (
    clear_evaluation_caches,
    mission_result_row,
    run_mission,
)


RUNNER_VERSION = "confirmation-runner"
MIRA_INITIAL_FRACTION = 0.40
MIRA_BASE_K = 5
CORE_ALGORITHMS = ("MIRA-PRM", "PRM", "PRM*", "LE-HG-PRM")
RESIDENT_ALGORITHMS = frozenset(("MIRA-PRM", "PRM", "PRM*"))
CONTEXTUAL_ALGORITHMS = frozenset(("LE-HG-PRM",))
MISSION_PATTERNS = ("cross_zone", "distributed", "clustered", "random")
UNIQUE_KEY_FIELDS = (
    "campaign",
    "map_family",
    "map_seed",
    "mission_id",
    "mission_seed",
    "planner_seed",
    "algorithm",
    "budget_value",
    "budget_scope",
    "comparison_scope",
)


# Explicit, stable output contract.  Keeping error rows in this same schema is
# important: a planner exception may make a claim invalid, but may never make
# an expected experimental unit disappear.
RAW_COLUMNS = (
    "row_status",
    "error_type",
    "error_message",
    "traceback",
    "failure_reason",
    "campaign",
    "mode",
    "map_family",
    "map_seed",
    "map_name",
    "map_hash",
    "mission_id",
    "mission_index",
    "mission_seed",
    "mission_pattern",
    "planner_seed_index",
    "planner_seed",
    "route_hash",
    "algorithm",
    "execution_rank",
    "planner_reported_success",
    "success",
    "validated_success",
    "success_fraction",
    "completed_queries",
    "timed_out",
    "timeout_seconds",
    "timing_schema",
    "timing_complete",
    "total_planning_time",
    "setup_time",
    "setup_cpu_time",
    "preprocess_time",
    "build_time",
    "query_time",
    "query_cpu_time",
    "total_planning_cpu_time",
    "postprocess_time",
    "evaluation_time",
    "evaluation_cpu_time",
    "metric_evaluation_time",
    "reference_evaluation_time",
    "amortized_time",
    "mean_query_time",
    "total_path_length",
    "total_raw_path_length",
    "mean_reference_ratio",
    "mean_stretch",
    "mean_path_turning",
    "mean_turn_count",
    "mean_total_turning",
    "mission_min_clearance",
    "mean_min_clearance",
    "mean_clearance_p05",
    "mean_clearance",
    "collision_cells",
    "out_of_bounds_cells",
    "invalid_segments",
    "goal_mismatch_count",
    "clearance_cells_checked",
    "clearance_schema",
    "graph_builds",
    "initial_nodes",
    "final_nodes",
    "added_nodes",
    "graph_edges",
    "collision_checks",
    "collision_cache_hits",
    "logical_collision_checks",
    "expansions",
    "candidate_attempts",
    "rejected_candidates",
    "deterministic_bridge_nodes",
    "stochastic_refinement_nodes",
    "bridge_recovery_attempts",
    "bridge_recovery_successes",
    "sampled_peak_rss_mb",
    "budget_value",
    "initial_budget",
    "budget_scope",
    "comparison_scope",
    "budget_compliant",
    "contextual_only",
    "source_tree_hash",
    "config_hash",
    "study_manifest_hash",
    "unit_key",
    "worker_pid",
    "started_utc",
    "ended_utc",
)


REQUIRED_NON_NULL = frozenset(
    (
        "row_status",
        "campaign",
        "mode",
        "map_family",
        "map_seed",
        "map_name",
        "map_hash",
        "mission_id",
        "mission_seed",
        "planner_seed",
        "route_hash",
        "algorithm",
        "execution_rank",
        "planner_reported_success",
        "success",
        "validated_success",
        "timed_out",
        "timeout_seconds",
        "total_planning_time",
        "budget_value",
        "budget_scope",
        "comparison_scope",
        "budget_compliant",
        "contextual_only",
        "source_tree_hash",
        "config_hash",
        "study_manifest_hash",
        "unit_key",
    )
)


@dataclass(frozen=True)
class ModeSpec:
    name: str
    map_seeds: tuple[int, ...]
    missions_per_map: int
    planner_seed_count: int
    map_height: int
    map_width: int
    service_point_count: int
    n_targets: int
    core_node_budget: int
    resource_budgets: tuple[int, ...]
    resource_map_count_per_family: int
    resource_missions_per_map: int
    resource_planner_seed_count: int
    timeout_seconds: float


MODE_SPECS: dict[str, ModeSpec] = {
    "smoke": ModeSpec(
        name="smoke",
        map_seeds=(9101,),
        missions_per_map=1,
        planner_seed_count=1,
        map_height=48,
        map_width=64,
        service_point_count=8,
        n_targets=2,
        core_node_budget=32,
        resource_budgets=(24,),
        resource_map_count_per_family=1,
        resource_missions_per_map=1,
        resource_planner_seed_count=1,
        timeout_seconds=10.0,
    ),
    "confirmation": ModeSpec(
        name="confirmation",
        # 4101 was used only for pre-freeze generator calibration and is
        # deliberately excluded.  These seeds were not inspected before the
        #  confirmation manifest was frozen.
        map_seeds=(5201, 5202, 5203, 5204),
        missions_per_map=4,
        planner_seed_count=3,
        map_height=96,
        map_width=128,
        service_point_count=12,
        n_targets=6,
        core_node_budget=120,
        resource_budgets=(72, 120, 168),
        resource_map_count_per_family=2,
        resource_missions_per_map=2,
        resource_planner_seed_count=2,
        timeout_seconds=60.0,
    ),
    "paper": ModeSpec(
        name="paper",
        map_seeds=tuple(range(7101, 7113)),
        missions_per_map=4,
        planner_seed_count=5,
        map_height=160,
        map_width=220,
        service_point_count=12,
        n_targets=8,
        core_node_budget=420,
        resource_budgets=(100, 220, 420),
        resource_map_count_per_family=4,
        resource_missions_per_map=4,
        resource_planner_seed_count=3,
        timeout_seconds=120.0,
    ),
}


def get_mode_spec(mode: str) -> ModeSpec:
    try:
        return MODE_SPECS[mode]
    except KeyError as exc:
        raise KeyError(f"unknown Exp.9 mode: {mode!r}") from exc


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _stable_seed(*parts: object) -> int:
    digest = hashlib.sha256(
        "\x1f".join(str(part) for part in parts).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def route_hash(route_points: Sequence[tuple[int, int]]) -> str:
    canonical = [[int(row), int(column)] for row, column in route_points]
    return _sha256_value(canonical)


def _source_files() -> list[Path]:
    directories = ("mira_prm", "experiments", "tests", "tools")
    suffixes = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml"}
    files: set[Path] = set()
    for directory in directories:
        base = ROOT / directory
        if not base.exists():
            continue
        for path in base.rglob("*"):
            relative_parts = path.relative_to(ROOT).parts
            excluded = any(
                part.startswith(".")
                or part
                in {
                    "results",
                    "outputs",
                    "output",
                    "__pycache__",
                    ".test_deps",
                    ".test_mpl",
                    ".pytest_cache",
                }
                for part in relative_parts
            )
            if (
                path.is_file()
                and path.suffix.lower() in suffixes
                and not excluded
            ):
                files.add(path)
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix.lower() in suffixes:
            files.add(path)
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def source_tree_manifest(*, include_files: bool = True) -> dict[str, Any]:
    entries = []
    digest = hashlib.sha256()
    source_files = _source_files()
    for path in source_files:
        relative = path.relative_to(ROOT).as_posix()
        content = path.read_bytes()
        file_hash = hashlib.sha256(content).hexdigest()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
        if include_files:
            entries.append(
                {"path": relative, "sha256": file_hash, "bytes": len(content)}
            )
    manifest: dict[str, Any] = {
        "algorithm": "sha256(path\\0sha256(content)\\n)",
        "source_tree_sha256": digest.hexdigest(),
        "file_count": len(source_files),
    }
    if include_files:
        manifest["files"] = entries
    return manifest


def planner_config_for(spec: ModeSpec, node_budget: int | None = None) -> PlannerConfig:
    budget = int(spec.core_node_budget if node_budget is None else node_budget)
    if spec.name == "paper":
        base = PlannerConfig()
    else:
        base = replace(
            PlannerConfig(),
            k_neighbors=8 if spec.name == "smoke" else 9,
            refinement_budget=10 if spec.name == "smoke" else 18,
            feedback_min_budget=3 if spec.name == "smoke" else 4,
            local_repair_budget=18 if spec.name == "smoke" else 30,
        )
    return replace(base, n_points=budget)


def _resource_invocation(
    spec: ModeSpec,
    algorithm: str,
    total_budget: int,
    route_point_count: int,
) -> tuple[PlannerConfig, int, str, str, bool]:
    """Return a planner config and the frozen budget interpretation.

    MIRA receives an initial resident roadmap plus an explicitly bounded growth
    allowance.  PRM/PRM* receive the same final resident-node ceiling.  LE-HG
    rebuilds per query and is therefore retained only as contextual evidence.
    """
    if algorithm == "MIRA-PRM":
        initial = max(
            route_point_count,
            int(math.ceil(total_budget * MIRA_INITIAL_FRACTION)),
        )
        growth = max(0, total_budget - initial)
        base = planner_config_for(spec, initial)
        cfg = replace(
            base,
            n_points=initial,
            k_neighbors=MIRA_BASE_K,
            refinement_budget=max(1, min(base.refinement_budget, growth)) if growth else 1,
            feedback_enabled=bool(growth),
            max_total_refinement_nodes=growth,
            max_feedback_growth_ratio=growth / max(initial, 1),
        )
        return cfg, initial, "max_resident_nodes", "matched_resident", False
    cfg = replace(
        planner_config_for(spec, total_budget),
        n_points=total_budget,
        max_total_refinement_nodes=0,
        feedback_enabled=False,
    )
    if algorithm in RESIDENT_ALGORITHMS:
        return cfg, total_budget, "max_resident_nodes", "matched_resident", False
    if algorithm in CONTEXTUAL_ALGORITHMS:
        return cfg, total_budget, "per_query_rebuilt_nodes", "per_query_context", True
    raise KeyError(f"algorithm has no registered resource semantics: {algorithm}")


def _unit_key(values: Mapping[str, Any]) -> str:
    return "|".join(f"{field}={values[field]}" for field in UNIQUE_KEY_FIELDS)


def _ordered_algorithms(order_seed: int) -> list[str]:
    algorithms = list(CORE_ALGORITHMS)
    random.Random(order_seed).shuffle(algorithms)
    return algorithms


@lru_cache(maxsize=None)
def _frozen_mission_identity(
    spec: ModeSpec,
    family: str,
    map_seed: int,
    map_index: int,
    mission_index: int,
) -> tuple[int, int, str, str]:
    """Regenerate each frozen map/mission only once while building a plan."""
    mission_id = map_index * spec.missions_per_map + mission_index
    mission_seed = _stable_seed(
        RUNNER_VERSION, "mission", family, map_seed, mission_index
    )
    pattern = MISSION_PATTERNS[mission_index % len(MISSION_PATTERNS)]
    env = generate_holdout_map(
        family,
        map_seed,
        height=spec.map_height,
        width=spec.map_width,
        service_point_count=spec.service_point_count,
    )
    mission = generate_mission(
        env,
        spec.n_targets,
        pattern,
        mission_seed,
        mission_id,
    )
    return mission_id, mission_seed, pattern, route_hash(mission.route_points)


def _group_for(
    *,
    campaign: str,
    spec: ModeSpec,
    map_entry: Mapping[str, Any],
    map_index: int,
    mission_index: int,
    planner_seed_index: int,
    budget_value: int,
) -> dict[str, Any]:
    family = str(map_entry["family"])
    map_seed = int(map_entry["map_seed"])
    mission_id, mission_seed, pattern, frozen_route_hash = _frozen_mission_identity(
        spec, family, map_seed, map_index, mission_index
    )
    planner_seed = _stable_seed(
        RUNNER_VERSION,
        "planner",
        family,
        map_seed,
        mission_index,
        planner_seed_index,
    )
    order_seed = _stable_seed(
        RUNNER_VERSION,
        "execution-order",
        campaign,
        family,
        map_seed,
        mission_id,
        planner_seed,
        budget_value,
    )
    algorithm_order = _ordered_algorithms(order_seed)
    return {
        "campaign": campaign,
        "mode": spec.name,
        "map_family": family,
        "map_seed": map_seed,
        "map_name": str(map_entry["name"]),
        "map_hash": str(map_entry["map_sha256"]),
        "map_index": map_index,
        "mission_id": mission_id,
        "mission_index": mission_index,
        "mission_seed": mission_seed,
        "mission_pattern": pattern,
        "planner_seed_index": planner_seed_index,
        "planner_seed": planner_seed,
        "route_hash": frozen_route_hash,
        "budget_value": int(budget_value),
        "timeout_seconds": float(spec.timeout_seconds),
        "algorithm_order": algorithm_order,
    }


def _expand_expected_keys(groups: Iterable[Mapping[str, Any]]) -> list[str]:
    expected = []
    for group in groups:
        for algorithm in group["algorithm_order"]:
            if group["campaign"] == "unseen_core":
                if algorithm in RESIDENT_ALGORITHMS:
                    budget_scope = "max_resident_nodes"
                    comparison_scope = "core_unseen_matched_ceiling"
                else:
                    budget_scope = "per_query_rebuilt_nodes"
                    comparison_scope = "core_unseen_context"
            elif algorithm in RESIDENT_ALGORITHMS:
                budget_scope = "max_resident_nodes"
                comparison_scope = "matched_resident"
            else:
                budget_scope = "per_query_rebuilt_nodes"
                comparison_scope = "per_query_context"
            expected.append(
                _unit_key(
                    {
                        **group,
                        "algorithm": algorithm,
                        "budget_scope": budget_scope,
                        "comparison_scope": comparison_scope,
                    }
                )
            )
    return sorted(expected)


def _expected_execution_ranks(
    groups: Iterable[Mapping[str, Any]],
) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for group in groups:
        for rank, algorithm in enumerate(group["algorithm_order"], 1):
            single = dict(group)
            single["algorithm_order"] = [algorithm]
            key = _expand_expected_keys([single])[0]
            if key in ranks:
                raise AssertionError(f"duplicate expected Exp.9 key: {key}")
            ranks[key] = rank
    return dict(sorted(ranks.items()))


def build_execution_groups(spec: ModeSpec) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    holdout_manifest = build_holdout_manifest(
        spec.map_seeds,
        families=HOLDOUT_FAMILIES,
        height=spec.map_height,
        width=spec.map_width,
        service_point_count=spec.service_point_count,
    )
    map_entries = list(holdout_manifest["maps"])
    groups: list[dict[str, Any]] = []
    for map_index, map_entry in enumerate(map_entries):
        for mission_index in range(spec.missions_per_map):
            for planner_seed_index in range(spec.planner_seed_count):
                groups.append(
                    _group_for(
                        campaign="unseen_core",
                        spec=spec,
                        map_entry=map_entry,
                        map_index=map_index,
                        mission_index=mission_index,
                        planner_seed_index=planner_seed_index,
                        budget_value=spec.core_node_budget,
                    )
                )

    selected_resource_maps: list[tuple[int, Mapping[str, Any]]] = []
    family_seen: dict[str, int] = {family: 0 for family in HOLDOUT_FAMILIES}
    for map_index, map_entry in enumerate(map_entries):
        family = str(map_entry["family"])
        if family_seen[family] < spec.resource_map_count_per_family:
            selected_resource_maps.append((map_index, map_entry))
            family_seen[family] += 1
    for map_index, map_entry in selected_resource_maps:
        for mission_index in range(spec.resource_missions_per_map):
            for planner_seed_index in range(spec.resource_planner_seed_count):
                for budget in spec.resource_budgets:
                    groups.append(
                        _group_for(
                            campaign="matched_resident",
                            spec=spec,
                            map_entry=map_entry,
                            map_index=map_index,
                            mission_index=mission_index,
                            planner_seed_index=planner_seed_index,
                            budget_value=budget,
                        )
                    )
    return holdout_manifest, groups


def build_frozen_design(
    mode: str,
    workers: int,
    *,
    include_source_files: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spec = get_mode_spec(mode)
    holdout_manifest, groups = build_execution_groups(spec)
    source = source_tree_manifest(include_files=include_source_files)
    planner_config = asdict(planner_config_for(spec))
    config = {
        "runner_version": RUNNER_VERSION,
        "mode_spec": asdict(spec),
        "core_algorithms": list(CORE_ALGORITHMS),
        "planner_config": planner_config,
        "workers": int(workers),
        "thread_environment": {
            name: os.environ.get(name, "")
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "warmup_policy": "one unrecorded fixed development-map run per algorithm per worker",
        "random_order_policy": "deterministic shuffle within map/mission/planner-seed/budget unit",
        "timeout_policy": "frozen soft deadline; actual exit time retained; over-deadline result is failure",
        "resource_policy": {
            "resident_algorithms": sorted(RESIDENT_ALGORITHMS),
            "contextual_algorithms": sorted(CONTEXTUAL_ALGORITHMS),
            "mira_initial_fraction": MIRA_INITIAL_FRACTION,
            "mira_base_k": MIRA_BASE_K,
            "profile_selection": "frozen from development maps only; full mechanisms retained; speed-vs-PRM gate expected to remain empirical",
            "le_hg_in_resident_contrast": False,
            "unseen_core_uses_matched_resident_ceiling": True,
        },
    }
    config_hash = _sha256_value(config)
    expected_keys = _expand_expected_keys(groups)
    expected_ranks = _expected_execution_ranks(groups)
    missions_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    for group in groups:
        mission_key = (
            str(group["map_family"]),
            int(group["map_seed"]),
            int(group["mission_id"]),
        )
        missions_by_key[mission_key] = {
            "map_family": group["map_family"],
            "map_seed": group["map_seed"],
            "map_hash": group["map_hash"],
            "mission_id": group["mission_id"],
            "mission_index": group["mission_index"],
            "mission_seed": group["mission_seed"],
            "mission_pattern": group["mission_pattern"],
            "route_hash": group["route_hash"],
        }
    frozen_missions = [missions_by_key[key] for key in sorted(missions_by_key)]
    core_rows = sum(
        len(group["algorithm_order"])
        for group in groups
        if group["campaign"] == "unseen_core"
    )
    resource_rows = len(expected_keys) - core_rows
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "runner_version": RUNNER_VERSION,
        "evidence_boundary": (
            "internal generated holdout only; no external-map or paper-completion claim"
        ),
        "results_reused": False,
        "holdout_generator_version": HOLDOUT_GENERATOR_VERSION,
        "source": source,
        "source_tree_hash": source["source_tree_sha256"],
        "config": config,
        "config_hash": config_hash,
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "host": os.environ.get("COMPUTERNAME", "unknown"),
        },
        "maps": holdout_manifest,
        "missions": frozen_missions,
        "missions_sha256": _sha256_value(frozen_missions),
        "unique_key_fields": list(UNIQUE_KEY_FIELDS),
        "required_non_null_fields": sorted(REQUIRED_NON_NULL),
        "raw_columns": list(RAW_COLUMNS),
        "expected_row_counts": {
            "unseen_core": core_rows,
            "matched_resident_including_context": resource_rows,
            "total": len(expected_keys),
        },
        "expected_exact_keys": expected_keys,
        "expected_exact_keys_sha256": _sha256_value(expected_keys),
        "expected_execution_ranks": expected_ranks,
        "expected_execution_ranks_sha256": _sha256_value(expected_ranks),
        "raw_write_policy": "append-only JSONL; canonical CSV derived by parent process",
    }
    manifest["study_manifest_hash"] = _sha256_value(manifest)
    for group in groups:
        group["source_tree_hash"] = manifest["source_tree_hash"]
        group["config_hash"] = config_hash
        group["study_manifest_hash"] = manifest["study_manifest_hash"]
    return manifest, groups


_WORKER_WARMED = False


def _warm_worker() -> None:
    global _WORKER_WARMED
    if _WORKER_WARMED:
        return
    env = get_bess_map("regular")
    names = list(env.service_points)[:2]
    route = [env.start] + [env.service_points[name] for name in names]
    cfg = replace(
        PlannerConfig(),
        n_points=40,
        k_neighbors=6,
        refinement_budget=4,
        feedback_min_budget=2,
        max_total_refinement_nodes=8,
        local_repair_budget=8,
    )
    for index, algorithm in enumerate(CORE_ALGORITHMS):
        try:
            run_mission(algorithm, env.grid, route, cfg, 600_001 + index)
        except Exception:
            # Warm-up is deliberately outside evidence.  A real algorithm
            # failure must still be captured on its registered evidence row.
            pass
    clear_evaluation_caches()
    _WORKER_WARMED = True


def _base_row(group: Mapping[str, Any], algorithm: str, rank: int) -> dict[str, Any]:
    if group["campaign"] == "unseen_core":
        if algorithm in RESIDENT_ALGORITHMS:
            budget_scope = "max_resident_nodes"
            comparison_scope = "core_unseen_matched_ceiling"
            contextual_only = False
        else:
            budget_scope = "per_query_rebuilt_nodes"
            comparison_scope = "core_unseen_context"
            contextual_only = True
        initial_budget = int(group["budget_value"])
    elif algorithm in RESIDENT_ALGORITHMS:
        budget_scope = "max_resident_nodes"
        comparison_scope = "matched_resident"
        contextual_only = False
        initial_budget = int(group["budget_value"])
    else:
        budget_scope = "per_query_rebuilt_nodes"
        comparison_scope = "per_query_context"
        contextual_only = True
        initial_budget = int(group["budget_value"])
    values = {
        "campaign": group["campaign"],
        "mode": group["mode"],
        "map_family": group["map_family"],
        "map_seed": group["map_seed"],
        "map_name": group["map_name"],
        "map_hash": group["map_hash"],
        "mission_id": group["mission_id"],
        "mission_index": group["mission_index"],
        "mission_seed": group["mission_seed"],
        "mission_pattern": group["mission_pattern"],
        "planner_seed_index": group["planner_seed_index"],
        "planner_seed": group["planner_seed"],
        "route_hash": group["route_hash"],
        "algorithm": algorithm,
        "execution_rank": rank,
        "timeout_seconds": group["timeout_seconds"],
        "budget_value": group["budget_value"],
        "initial_budget": initial_budget,
        "budget_scope": budget_scope,
        "comparison_scope": comparison_scope,
        "contextual_only": contextual_only,
        "source_tree_hash": group["source_tree_hash"],
        "config_hash": group["config_hash"],
        "study_manifest_hash": group["study_manifest_hash"],
    }
    values["unit_key"] = _unit_key(values)
    return values


def _normal_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _complete_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    return {column: _normal_scalar(row.get(column)) for column in RAW_COLUMNS}


def _error_row(
    group: Mapping[str, Any],
    algorithm: str,
    rank: int,
    exc: BaseException,
    started_utc: str,
    started_wall: int,
    started_cpu: int,
) -> dict[str, Any]:
    ended_utc = datetime.now(timezone.utc).isoformat()
    wall = (time.perf_counter_ns() - started_wall) * 1e-9
    cpu = (time.process_time_ns() - started_cpu) * 1e-9
    row = {
        **_base_row(group, algorithm, rank),
        "row_status": "error",
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
        "failure_reason": "exception",
        "success": False,
        "planner_reported_success": False,
        "validated_success": False,
        "success_fraction": 0.0,
        "completed_queries": 0,
        "timed_out": wall > float(group["timeout_seconds"]),
        "timing_schema": "external_exception_clock",
        "timing_complete": False,
        "total_planning_time": wall,
        "total_planning_cpu_time": cpu,
        "budget_compliant": False,
        "worker_pid": os.getpid(),
        "started_utc": started_utc,
        "ended_utc": ended_utc,
    }
    return _complete_schema(row)


def _execute_group(group: Mapping[str, Any], *, warmup: bool = True) -> list[dict[str, Any]]:
    if warmup:
        _warm_worker()
    spec = get_mode_spec(str(group["mode"]))
    env = generate_holdout_map(
        str(group["map_family"]),
        int(group["map_seed"]),
        height=spec.map_height,
        width=spec.map_width,
        service_point_count=spec.service_point_count,
    )
    if holdout_map_hash(env) != group["map_hash"]:
        raise AssertionError("worker regenerated a map with a non-frozen hash")
    mission = generate_mission(
        env,
        spec.n_targets,
        str(group["mission_pattern"]),
        int(group["mission_seed"]),
        int(group["mission_id"]),
    )
    if route_hash(mission.route_points) != group["route_hash"]:
        raise AssertionError("worker regenerated a route with a non-frozen hash")

    rows: list[dict[str, Any]] = []
    rank_map = group.get("execution_rank_map", {})
    for current_rank, algorithm in enumerate(group["algorithm_order"], 1):
        rank = int(rank_map.get(algorithm, current_rank))
        started_utc = datetime.now(timezone.utc).isoformat()
        started_wall = time.perf_counter_ns()
        started_cpu = time.process_time_ns()
        try:
            if group["campaign"] == "unseen_core":
                (
                    cfg,
                    initial_budget,
                    budget_scope,
                    comparison_scope,
                    contextual_only,
                ) = _resource_invocation(
                    spec,
                    algorithm,
                    int(group["budget_value"]),
                    len(mission.route_points),
                )
                if algorithm in RESIDENT_ALGORITHMS:
                    comparison_scope = "core_unseen_matched_ceiling"
                else:
                    comparison_scope = "core_unseen_context"
            else:
                (
                    cfg,
                    initial_budget,
                    budget_scope,
                    comparison_scope,
                    contextual_only,
                ) = _resource_invocation(
                    spec,
                    algorithm,
                    int(group["budget_value"]),
                    len(mission.route_points),
                )
            result = run_mission(
                algorithm,
                env.grid,
                mission.route_points,
                cfg,
                int(group["planner_seed"]),
            )
            row = mission_result_row(result)
            goal_mismatch_count = 0
            for query, expected_start, expected_goal in zip(
                result.segment_results,
                mission.route_points[:-1],
                mission.route_points[1:],
            ):
                if not query.success:
                    continue
                if (
                    not query.path
                    or tuple(query.path[0]) != tuple(expected_start)
                    or tuple(query.path[-1]) != tuple(expected_goal)
                ):
                    goal_mismatch_count += 1
            out_of_bounds_cells = sum(
                int(query.metadata.get("out_of_bounds_cells", 0))
                for query in result.segment_results
            )
            clearance_schemas = {
                str(query.metadata.get("clearance_schema", ""))
                for query in result.segment_results
                if query.metadata.get("clearance_schema")
            }
            row.update(_base_row(group, algorithm, rank))
            row.update(
                {
                    "row_status": "ok",
                    "error_type": "",
                    "error_message": "",
                    "traceback": "",
                    "initial_budget": initial_budget,
                    "budget_scope": budget_scope,
                    "comparison_scope": comparison_scope,
                    "contextual_only": contextual_only,
                    "worker_pid": os.getpid(),
                    "started_utc": started_utc,
                    "ended_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            timed_out = result.total_planning_time > float(group["timeout_seconds"])
            validated = bool(
                result.success
                and result.collision_cells == 0
                and result.invalid_segments == 0
                and out_of_bounds_cells == 0
                and goal_mismatch_count == 0
                and result.clearance_cells_checked > 0
            )
            if timed_out:
                failure_reason = "timeout"
            elif result.invalid_segments or result.collision_cells:
                failure_reason = "invalid_segment"
            elif goal_mismatch_count:
                failure_reason = "goal_mismatch"
            elif not result.timing_complete:
                failure_reason = "timing_invalid"
            elif not result.success:
                failure_reason = "no_path"
            else:
                failure_reason = ""
            budget_compliant = result.final_nodes <= int(group["budget_value"])
            if not budget_compliant and not failure_reason:
                failure_reason = "budget_nodes"
            row.update(
                {
                    "planner_reported_success": bool(result.success),
                    "success": bool(result.success and not timed_out),
                    "validated_success": bool(
                        validated
                        and not timed_out
                        and result.timing_complete
                        and budget_compliant
                    ),
                    "timed_out": timed_out,
                    "failure_reason": failure_reason,
                    "budget_compliant": budget_compliant,
                    "out_of_bounds_cells": out_of_bounds_cells,
                    "goal_mismatch_count": goal_mismatch_count,
                    "clearance_schema": (
                        next(iter(clearance_schemas))
                        if len(clearance_schemas) == 1
                        else "mixed_or_missing"
                    ),
                }
            )
            rows.append(_complete_schema(row))
        except BaseException as exc:  # preserve every registered key
            rows.append(
                _error_row(
                    group,
                    algorithm,
                    rank,
                    exc,
                    started_utc,
                    started_wall,
                    started_cpu,
                )
            )
    return rows


def _write_json_once(path: Path, value: Mapping[str, Any]) -> None:
    encoded = _canonical_json_bytes(value) + b"\n"
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError(f"frozen manifest differs from existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, delete=False, prefix=f".{path.name}."
    ) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _append_json_line(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = _canonical_json_bytes(row).decode("utf-8")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise RuntimeError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(value)
    return rows


def _sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(field) for field in UNIQUE_KEY_FIELDS)


def _write_canonical_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    ordered = sorted(rows, key=_sort_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=path.parent,
        delete=False,
        prefix=f".{path.name}.",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RAW_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def validate_rows(rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]) -> dict[str, Any]:
    expected = set(manifest["expected_exact_keys"])
    expected_ranks = manifest["expected_execution_ranks"]
    seen: dict[str, int] = {}
    unexpected = []
    missing_required: dict[str, int] = {field: 0 for field in REQUIRED_NON_NULL}
    successful_metric_na: dict[str, int] = {
        field: 0
        for field in (
            "setup_time",
            "query_time",
            "total_planning_cpu_time",
            "total_path_length",
            "mission_min_clearance",
            "collision_cells",
            "invalid_segments",
            "final_nodes",
            "graph_edges",
            "collision_checks",
            "logical_collision_checks",
        )
    }
    hash_mismatches = 0
    execution_rank_mismatches = 0
    for row in rows:
        key = str(row.get("unit_key", ""))
        seen[key] = seen.get(key, 0) + 1
        if key not in expected:
            unexpected.append(key)
        elif int(row.get("execution_rank", -1)) != int(expected_ranks[key]):
            execution_rank_mismatches += 1
        for field in REQUIRED_NON_NULL:
            if row.get(field) is None or row.get(field) == "":
                missing_required[field] += 1
        if bool(row.get("validated_success")):
            for field in successful_metric_na:
                if row.get(field) is None:
                    successful_metric_na[field] += 1
        if (
            row.get("source_tree_hash") != manifest["source_tree_hash"]
            or row.get("config_hash") != manifest["config_hash"]
            or row.get("study_manifest_hash") != manifest["study_manifest_hash"]
        ):
            hash_mismatches += 1
    duplicate = sorted(key for key, count in seen.items() if count > 1)
    missing = sorted(expected - set(seen))
    unexpected = sorted(set(unexpected))
    missing_required = {
        field: count for field, count in sorted(missing_required.items()) if count
    }
    successful_metric_na = {
        field: count for field, count in sorted(successful_metric_na.items()) if count
    }
    error_rows = sum(row.get("row_status") != "ok" for row in rows)
    budget_violations = sum(not bool(row.get("budget_compliant")) for row in rows)
    timing_invalid = sum(not bool(row.get("timing_complete")) for row in rows)
    integrity_ok = not any(
        (
            duplicate,
            missing,
            unexpected,
            missing_required,
            successful_metric_na,
            hash_mismatches,
            execution_rank_mismatches,
            error_rows,
            budget_violations,
            timing_invalid,
        )
    )
    return {
        "integrity_status": "PASS" if integrity_ok else "FAIL",
        "claim_ready": integrity_ok and manifest["config"]["mode_spec"]["name"] != "smoke",
        "actual_rows": len(rows),
        "expected_rows": len(expected),
        "duplicate_keys": duplicate,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "missing_required_counts": missing_required,
        "successful_metric_na_counts": successful_metric_na,
        "hash_mismatches": hash_mismatches,
        "execution_rank_mismatches": execution_rank_mismatches,
        "error_rows": error_rows,
        "budget_violations": budget_violations,
        "timing_invalid_rows": timing_invalid,
        "validated_success_rows": sum(bool(row.get("validated_success")) for row in rows),
        "study_manifest_hash": manifest["study_manifest_hash"],
    }


def _pending_groups(
    groups: Sequence[Mapping[str, Any]],
    completed_keys: set[str],
) -> list[dict[str, Any]]:
    pending = []
    for group in groups:
        original_order = list(group["algorithm_order"])
        expected_by_algorithm: dict[str, str] = {}
        for algorithm in original_order:
            single = dict(group)
            single["algorithm_order"] = [algorithm]
            expected_by_algorithm[algorithm] = _expand_expected_keys([single])[0]
        remaining = [
            algorithm
            for algorithm in original_order
            if expected_by_algorithm[algorithm] not in completed_keys
        ]
        if remaining:
            pending_group = dict(group)
            pending_group["algorithm_order"] = remaining
            pending_group["execution_rank_map"] = {
                algorithm: rank
                for rank, algorithm in enumerate(original_order, 1)
            }
            pending.append(pending_group)
    return pending


def run(
    mode: str = "confirmation",
    workers: int = 1,
    output_root: str | Path | None = None,
    *,
    resume: bool = False,
    plan_only: bool = False,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be at least one")
    destination = (
        Path(output_root)
        if output_root is not None
        else ROOT / "results" / "exp9_confirmation" / mode
    )
    destination = destination.resolve()
    manifest_path = destination / "manifest.json"
    jsonl_path = destination / "raw.jsonl"
    errors_path = destination / "errors.jsonl"
    csv_path = destination / "raw.csv"
    integrity_path = destination / "integrity.json"

    if not resume and any(
        path.exists()
        for path in (manifest_path, jsonl_path, errors_path, csv_path, integrity_path)
    ):
        raise FileExistsError(
            f"output already exists at {destination}; pass --resume or choose a new output root"
        )

    manifest, groups = build_frozen_design(mode, workers)
    _write_json_once(manifest_path, manifest)
    if plan_only:
        return {
            "status": "PLANNED_ONLY",
            "output_root": str(destination),
            "expected_rows": manifest["expected_row_counts"]["total"],
            "study_manifest_hash": manifest["study_manifest_hash"],
        }

    existing = _read_json_lines(jsonl_path)
    if existing and not resume:
        raise FileExistsError(f"append-only raw data already exists: {jsonl_path}")
    existing_keys = [str(row.get("unit_key", "")) for row in existing]
    if len(existing_keys) != len(set(existing_keys)):
        raise RuntimeError("resume refused: raw.jsonl already contains duplicate keys")
    if any(
        row.get("study_manifest_hash") != manifest["study_manifest_hash"]
        for row in existing
    ):
        raise RuntimeError("resume refused: raw rows do not match the frozen manifest")
    pending = _pending_groups(groups, set(existing_keys))

    def persist(group_rows: Sequence[Mapping[str, Any]]) -> None:
        for row in group_rows:
            _append_json_line(jsonl_path, row)
            if row.get("row_status") != "ok":
                _append_json_line(errors_path, row)

    if workers == 1:
        for group in pending:
            persist(_execute_group(group))
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_execute_group, group): group for group in pending}
            for future in as_completed(futures):
                group = futures[future]
                try:
                    persist(future.result())
                except BaseException as exc:
                    # A group-level failure (for example, map regeneration)
                    # still produces every expected algorithm row.
                    synthetic_rows = []
                    rank_map = group.get("execution_rank_map", {})
                    for current_rank, algorithm in enumerate(group["algorithm_order"], 1):
                        rank = int(rank_map.get(algorithm, current_rank))
                        now = datetime.now(timezone.utc).isoformat()
                        synthetic_rows.append(
                            _error_row(
                                group,
                                algorithm,
                                rank,
                                exc,
                                now,
                                time.perf_counter_ns(),
                                time.process_time_ns(),
                            )
                        )
                    persist(synthetic_rows)

    rows = _read_json_lines(jsonl_path)
    _write_canonical_csv(csv_path, rows)
    integrity = validate_rows(rows, manifest)
    _write_json_once(integrity_path, integrity)
    return {
        **integrity,
        "status": "COMPLETE" if not integrity["missing_keys"] else "INCOMPLETE",
        "output_root": str(destination),
        "manifest": str(manifest_path),
        "raw_jsonl": str(jsonl_path),
        "raw_csv": str(csv_path),
        "errors_jsonl": str(errors_path),
        "integrity": str(integrity_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the frozen  internal holdout confirmation campaign."
    )
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_SPECS),
        default="confirmation",
        help="smoke is engineering-only; confirmation/paper are frozen profiles",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 8)),
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="write and report the frozen manifest without running planners",
    )
    arguments = parser.parse_args(argv)
    result = run(
        arguments.mode,
        arguments.workers,
        arguments.output_root,
        resume=arguments.resume,
        plan_only=arguments.plan_only,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("integrity_status", "PASS") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
