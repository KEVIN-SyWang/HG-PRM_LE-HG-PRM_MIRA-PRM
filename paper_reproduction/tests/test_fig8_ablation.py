from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_all import descriptive_group_columns
from figures.fig4 import add_reference_ratio
from figures.fig8 import (
    _evidence_banner,
    ablation_summary,
    write_ablation_artifact,
)


ROOT = Path(__file__).resolve().parents[1]


def _checked_in_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(ROOT / "results" / "exp6_ablation" / "raw.csv")
    raw["success"] = pd.to_numeric(raw["success"], errors="coerce")
    raw = add_reference_ratio(raw)
    return raw, ablation_summary(raw)


def test_paper_ablation_profile_is_reported_correctly():
    raw, _ = _checked_in_summary()

    headline, detail, quick = _evidence_banner(raw)

    assert quick is False
    assert "50 missions × 12 seeds" in headline
    assert "inferential claims require the paired Exp.6 tables" in detail


def test_cumulative_ablation_preserves_non_monotonic_path_result():
    _, summary = _checked_in_summary()
    cumulative = summary[
        summary["ablation_design"] == "cumulative"
    ].set_index("variant")

    assert np.isclose(
        cumulative.loc["Uniform-PRM", "normalized_path_length"],
        1.146794343146106,
    )
    assert np.isclose(
        cumulative.loc["+Structure", "normalized_path_length"],
        1.0921755843902157,
    )
    assert cumulative.loc["+Structure", "direction"] == "better"
    assert cumulative.loc["+Inspection", "direction"] == "worse"
    assert cumulative.loc["+Mission", "direction"] == "better"
    assert cumulative.loc["MIRA-PRM", "direction"] == "better"


def test_leave_one_out_dumbbells_use_full_mira_as_reference():
    _, summary = _checked_in_summary()
    leave_one_out = summary[
        summary["ablation_design"] == "leave_one_out"
    ].set_index("variant")

    assert np.isclose(
        leave_one_out.loc["MIRA-PRM", "normalized_path_length"],
        1.0419044520866345,
    )
    assert leave_one_out.loc["−Structure", "direction"] == "worse"
    assert leave_one_out.loc["−Inspection", "direction"] == "better"
    assert leave_one_out.loc["−Mission", "direction"] == "worse"
    assert leave_one_out.loc["−Feedback", "direction"] == "worse"
    assert (
        leave_one_out.loc["−Mission", "delta_reference"]
        == "Full MIRA"
    )


def test_ablation_artifact_records_the_paper_profile():
    raw, summary = _checked_in_summary()

    path = write_ablation_artifact(raw, summary)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["source_raw_path"] == "results/exp6_ablation/raw.csv"
    assert len(payload["source_raw_sha256"]) == 64
    assert payload["profile"] == "paper"
    assert payload["mission_count"] == 50
    assert payload["seed_count"] == 12
    assert payload["raw_row_count"] == 6000
    assert payload["evidence_status"] == "descriptive_ablation_summary"
    assert payload["uncertainty_displayed"] is False
    assert len(payload["numeric_summary_records"]) == 10


def test_descriptive_summary_never_merges_the_two_ablation_designs():
    frame = pd.DataFrame(
        {
            "algorithm": ["MIRA-PRM", "MIRA-PRM"],
            "variant": ["MIRA-PRM", "MIRA-PRM"],
            "ablation_design": ["cumulative", "leave_one_out"],
            "total_planning_time": [1.0, 2.0],
        }
    )

    group_columns = descriptive_group_columns(frame)
    grouped = frame.groupby(group_columns, dropna=False).size()

    assert "ablation_design" in group_columns
    assert len(grouped) == 2
