"""Planner registry and experiment-specific comparator sets."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    role: str
    family: str
    persistent: bool
    paper_facing: bool = True
    note: str = ""


BASELINES: dict[str, BaselineSpec] = {
    "A*": BaselineSpec(
        "A*", "deterministic reference", "grid search", False,
        note="Common collision model and common path post-processing.",
    ),
    "PRM-Rebuild": BaselineSpec(
        "PRM-Rebuild", "execution-mode control", "roadmap", False, False,
        note="Not a new algorithm; standard PRM deliberately rebuilt per segment.",
    ),
    "PRM": BaselineSpec(
        "PRM", "canonical roadmap baseline", "roadmap", True,
        note="Classical two-phase multi-query PRM.",
    ),
    "PRM*": BaselineSpec(
        "PRM*", "asymptotic roadmap comparator", "roadmap", True,
        note="k-nearest PRM* with k(n)=ceil(k0 log n).",
    ),
    "HG-PRM": BaselineSpec(
        "HG-PRM", "direct predecessor", "heuristic roadmap", False,
        note=(
            "Transparent clean-room reimplementation from the public method "
            "description; exact authors' source code was not available in this package."
        ),
    ),
    "LE-HG-PRM": BaselineSpec(
        "LE-HG-PRM", "structure-aware predecessor", "heuristic roadmap", False,
        note="Clean Python rewrite of the supplied/reference LE-HG-PRM logic.",
    ),
    "RRT": BaselineSpec(
        "RRT", "tree-search comparator", "sampling tree", False,
    ),
    "RRT*": BaselineSpec(
        "RRT*", "asymptotic tree comparator", "sampling tree", False,
    ),
    "IAPF": BaselineSpec(
        "IAPF", "recent improved potential-field comparator", "potential field", False,
        note=(
            "Clean-room 2-D occupancy-grid adaptation of Huang et al., Robot "
            "47(5):696-707, 2025, DOI 10.13973/j.cnki.robot.240209; preserves "
            "sine-distance repulsion, boundary-group local-minimum escape, and adaptive step."
        ),
    ),
    "MMD-RRT": BaselineSpec(
        "MMD-RRT", "recent adaptive RRT comparator", "sampling tree", False,
        note=(
            "Clean-room 2-D adaptation of Yang et al., Meas. Sci. Technol. 36 "
            "076203, 2025, DOI 10.1088/1361-6501/ade557; preserves multi-mode "
            "sampling and obstacle-density-adaptive step. Greedy pruning uses the common postprocessor."
        ),
    ),
    "MIRA-PRM": BaselineSpec(
        "MIRA-PRM", "proposed", "mission-informed roadmap", True,
    ),
}


# Scientific coverage policy.  Mechanism-only experiments intentionally use
# variants rather than unrelated external planners; broad performance claims
# must come from the direct/extended benchmark scopes below.
EXPERIMENT_ALGORITHMS: dict[str, tuple[str, ...]] = {
    # Core multi-query comparison: direct references/predecessors plus PRM*.
    # RRT/RRT* are deliberately kept out because Exp.1 sweeps mission length;
    # their repeated single-query tree construction measures a different and
    # disproportionately expensive mechanism.  They are mandatory in Exp.7.
    "exp1_mission_scale": (
        "A*", "PRM-Rebuild", "PRM", "PRM*", "HG-PRM", "LE-HG-PRM", "MIRA-PRM"
    ),
    "exp4_target_distribution": (
        "A*", "PRM", "PRM*", "HG-PRM", "LE-HG-PRM", "MIRA-PRM"
    ),
    "exp7_extended_benchmark": (
        "A*", "PRM-Rebuild", "PRM", "PRM*", "HG-PRM", "LE-HG-PRM",
        "RRT", "RRT*", "IAPF", "MMD-RRT", "MIRA-PRM"
    ),
    # Representative qualitative paths should show distinct algorithmic
    # families, not the visually redundant per-segment rebuild control.
    "fig3_representative_paths": (
        "A*", "PRM", "PRM*", "HG-PRM", "LE-HG-PRM",
        "RRT", "RRT*", "IAPF", "MMD-RRT", "MIRA-PRM"
    ),
}


# Matched resident-roadmap experiment.  HG/LE-HG are evaluated as contextual
# per-query-budget comparators but are not pooled into the resident-roadmap
# inferential contrast because they rebuild a fresh graph for each segment.
MATCHED_RESIDENT_VARIANTS: tuple[str, ...] = (
    "PRM", "PRM*", "Structure-PRM", "Mission-static", "MIRA-PRM"
)
MATCHED_CONTEXT_BASELINES: tuple[str, ...] = ("HG-PRM", "LE-HG-PRM")


def algorithms_for(experiment: str) -> list[str]:
    try:
        return list(EXPERIMENT_ALGORITHMS[experiment])
    except KeyError as exc:
        raise KeyError(f"no baseline coverage policy declared for {experiment!r}") from exc


def validate_registry() -> None:
    for experiment, names in EXPERIMENT_ALGORITHMS.items():
        unknown = [name for name in names if name not in BASELINES]
        if unknown:
            raise AssertionError(f"{experiment} contains unregistered baselines: {unknown}")
        if len(names) != len(set(names)):
            raise AssertionError(f"{experiment} contains duplicate algorithms")
        if "MIRA-PRM" not in names:
            raise AssertionError(f"{experiment} must contain the proposed method")
    for name in MATCHED_CONTEXT_BASELINES:
        if name not in BASELINES:
            raise AssertionError(f"unregistered matched-budget context baseline: {name}")


validate_registry()
