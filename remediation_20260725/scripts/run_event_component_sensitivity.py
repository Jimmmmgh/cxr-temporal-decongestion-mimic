"""Analyse database-requeried output components and defensible calendar eras."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
OUT_RESTRICTED = REMEDIATION / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
SCRIPT_DIR = REMEDIATION / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from run_statistical_remediation import (  # noqa: E402
    OUTCOME,
    PAIRED_SCORE,
    fit_cluster_ols,
    load_clinical_frame,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    clinical = load_clinical_frame()
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    component_path = OUT_RESTRICTED / "interval_output_components.parquet"
    era_path = OUT_RESTRICTED / "temporal_era_mapping.parquet"
    components = pd.read_parquet(component_path)
    era = pd.read_parquet(era_path)
    component_columns = keys + [
        column
        for column in components.columns
        if column not in set(keys) | set(clinical.columns)
    ]
    frame = clinical.merge(
        components[component_columns],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    frame = frame.merge(
        era[
            keys
            + [
                "calendar_era",
                "pair_original_year_lower",
                "pair_original_year_upper",
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    required = [
        "interval_urine_output_official_ml_kg_h",
        "interval_nonurine_output_ml_kg_h",
        "rrt_active_during_interval",
        "thoracic_drain_output_positive",
        "chest_tube_placed_during_interval",
        "calendar_era",
    ]
    if frame[required].isna().any().any():
        missing = frame[required].isna().sum().to_dict()
        raise RuntimeError(f"Supplemental merge has missing values: {missing}")

    frame["any_rrt_or_thoracic_intervention"] = (
        frame["rrt_active_during_interval"].astype(bool)
        | frame["thoracic_drain_output_positive"].astype(bool)
        | frame["chest_tube_placed_during_interval"].astype(bool)
    )
    anchor_later = frame.loc[
        frame["anchor_year_group"].eq("2014 - 2016")
    ].copy()
    calendar_later = frame.loc[
        frame["calendar_era"].eq("later_from_2014")
    ].copy()
    calendar_discovery = frame.loc[
        frame["calendar_era"].eq("discovery_through_2013")
    ].copy()
    calendar_ambiguous = frame.loc[
        frame["calendar_era"].eq("ambiguous_2013_2014_boundary")
    ].copy()

    specifications = [
        (
            "anchor_group_later_total_output",
            anchor_later,
            "interval_output_ml_kg_h",
            "positive_for_more_output",
        ),
        (
            "anchor_group_later_official_urine_output",
            anchor_later,
            "interval_urine_output_official_ml_kg_h",
            "positive_for_more_output",
        ),
        (
            "anchor_group_later_nonurine_output",
            anchor_later,
            "interval_nonurine_output_ml_kg_h",
            "positive_for_more_output",
        ),
        (
            "anchor_group_later_net_balance_exclude_rrt",
            anchor_later.loc[~anchor_later["rrt_active_during_interval"]],
            OUTCOME,
            "negative_for_more_decongestion",
        ),
        (
            "anchor_group_later_net_balance_exclude_thoracic_drain",
            anchor_later.loc[
                ~anchor_later["thoracic_drain_output_positive"]
            ],
            OUTCOME,
            "negative_for_more_decongestion",
        ),
        (
            "anchor_group_later_net_balance_exclude_chest_tube_placement",
            anchor_later.loc[
                ~anchor_later["chest_tube_placed_during_interval"]
            ],
            OUTCOME,
            "negative_for_more_decongestion",
        ),
        (
            "anchor_group_later_net_balance_exclude_any_rrt_or_thoracic",
            anchor_later.loc[
                ~anchor_later["any_rrt_or_thoracic_intervention"]
            ],
            OUTCOME,
            "negative_for_more_decongestion",
        ),
        (
            "calendar_later_unambiguous_net_balance",
            calendar_later,
            OUTCOME,
            "negative_for_more_decongestion",
        ),
        (
            "calendar_discovery_unambiguous_net_balance",
            calendar_discovery,
            OUTCOME,
            "negative_for_more_decongestion",
        ),
        (
            "calendar_later_unambiguous_official_urine_output",
            calendar_later,
            "interval_urine_output_official_ml_kg_h",
            "positive_for_more_output",
        ),
        (
            "calendar_later_unambiguous_nonurine_output",
            calendar_later,
            "interval_nonurine_output_ml_kg_h",
            "positive_for_more_output",
        ),
        (
            "calendar_later_unambiguous_net_balance_exclude_any_rrt_or_thoracic",
            calendar_later.loc[
                ~calendar_later["any_rrt_or_thoracic_intervention"]
            ],
            OUTCOME,
            "negative_for_more_decongestion",
        ),
    ]
    rows: list[dict[str, object]] = []
    for name, subset, outcome, expected_direction in specifications:
        row, _ = fit_cluster_ols(
            subset,
            outcome,
            PAIRED_SCORE,
            subset=name,
            method="missing_indicator",
            multiplicity_family="event_component_and_calendar_sensitivity",
        )
        row["expected_direction"] = expected_direction
        row["direction_consistent"] = bool(
            row["effect_per_0_5_score"] > 0
            if expected_direction == "positive_for_more_output"
            else row["effect_per_0_5_score"] < 0
        )
        rows.append(row)
    result = pd.DataFrame(rows)
    result["p_holm"] = multipletests(result["p_value"], method="holm")[1]
    result["p_fdr_bh"] = multipletests(result["p_value"], method="fdr_bh")[1]
    output_path = RESULTS / "event_component_calendar_sensitivity.csv"
    result.to_csv(output_path, index=False)

    count_rows: list[dict[str, object]] = []
    for name, subset in [
        ("all_filtered_pairs", frame),
        ("anchor_group_later", anchor_later),
        ("calendar_later_unambiguous", calendar_later),
        ("calendar_discovery_unambiguous", calendar_discovery),
        ("calendar_ambiguous_boundary", calendar_ambiguous),
    ]:
        count_rows.append(
            {
                "subset": name,
                "pairs": int(len(subset)),
                "subjects": int(subset["subject_id"].nunique()),
                "rrt_active_pairs": int(
                    subset["rrt_active_during_interval"].sum()
                ),
                "thoracic_drain_positive_pairs": int(
                    subset["thoracic_drain_output_positive"].sum()
                ),
                "chest_tube_placed_pairs": int(
                    subset["chest_tube_placed_during_interval"].sum()
                ),
                "any_rrt_or_thoracic_pairs": int(
                    subset["any_rrt_or_thoracic_intervention"].sum()
                ),
            }
        )
    counts = pd.DataFrame(count_rows)
    count_path = RESULTS / "event_component_calendar_counts.csv"
    counts.to_csv(count_path, index=False)

    reproduction_difference = (
        frame["legacy_minus_reextracted_all_output_ml"].abs().max()
    )
    corrected_output_decomposition_difference = (
        frame["interval_fluid_output_ml"]
        - (
            frame["interval_urine_output_official_net_ml"]
            + frame["interval_nonurine_output_ml"]
        )
    ).abs().max()
    irrigant_correction_difference = (
        frame["all_output_minus_corrected_output_ml"]
        - frame["expected_irrigant_correction_ml"]
    ).abs().max()
    checks = {
        "all_filtered_pairs_have_component_rows": len(frame) == len(clinical),
        "all_filtered_pairs_have_calendar_mapping": bool(
            frame["calendar_era"].notna().all()
        ),
        "legacy_all_output_reproduced_exactly": bool(
            reproduction_difference <= 1e-8
        ),
        "corrected_output_equals_net_urine_plus_nonurine": bool(
            corrected_output_decomposition_difference <= 1e-8
        ),
        "irrigant_correction_matches_expected_two_times_input": bool(
            irrigant_correction_difference <= 1e-8
        ),
        "calendar_eras_mutually_exclusive_and_exhaustive": int(
            len(calendar_later)
            + len(calendar_discovery)
            + len(calendar_ambiguous)
        )
        == len(frame),
        "adjusted_p_values_bounded": bool(
            result[["p_holm", "p_fdr_bh"]].ge(0).all(axis=None)
            and result[["p_holm", "p_fdr_bh"]].le(1).all(axis=None)
        ),
    }
    audit = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "definitions": {
            "calendar_later_unambiguous": (
                "The lower bound of the pair's possible original-year interval "
                "is at least 2014."
            ),
            "calendar_discovery_unambiguous": (
                "The upper bound of the pair's possible original-year interval "
                "is at most 2013."
            ),
            "calendar_ambiguous_boundary": (
                "The possible original-year interval crosses the 2013/2014 "
                "boundary and is not forced into either era."
            ),
            "event_exclusion": (
                "RRT active, positive thoracic-drain output, or chest-tube "
                "placement at any time between both CXR timestamps."
            ),
        },
        "max_absolute_legacy_all_output_reproduction_difference_ml": float(
            reproduction_difference
        ),
        "max_absolute_corrected_output_decomposition_difference_ml": float(
            corrected_output_decomposition_difference
        ),
        "max_absolute_irrigant_correction_difference_ml": float(
            irrigant_correction_difference
        ),
        "inputs": {
            component_path.relative_to(REMEDIATION).as_posix(): sha256(
                component_path
            ),
            era_path.relative_to(REMEDIATION).as_posix(): sha256(era_path),
        },
        "outputs": {
            output_path.relative_to(REMEDIATION).as_posix(): sha256(output_path),
            count_path.relative_to(REMEDIATION).as_posix(): sha256(count_path),
        },
    }
    audit_path = QA / "event_component_calendar_sensitivity_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if not all(checks.values()):
        raise RuntimeError(f"Sensitivity QA failed: {checks}")
    print(result.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
