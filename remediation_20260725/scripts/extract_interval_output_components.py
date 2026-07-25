"""Re-extract exact-interval output components for fluid-balance remediation.

This read-only extraction retains output item identifiers so that recorded
urine, non-urine output, thoracic drainage, and renal-replacement-therapy
intervals can be distinguished. Row-level output remains under the restricted
remediation directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
OUT_RESTRICTED = REMEDIATION / "data" / "restricted"
QA = REMEDIATION / "qa"
OUT_RESTRICTED.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT / "scripts"))
from db_utils import connect_readonly  # noqa: E402


# Official MIMIC-IV derived urine-output concept, retrieved 25 July 2026:
# https://github.com/MIT-LCP/mimic-code/blob/main/
# mimic-iv/concepts/measurement/urine_output.sql
URINE_ITEMIDS = {
    226557,  # R Ureteral Stent
    226558,  # L Ureteral Stent
    226559,  # Foley
    226560,  # Void
    226561,  # Condom Cath
    226563,  # Suprapubic
    226564,  # R Nephrostomy
    226565,  # L Nephrostomy
    226567,  # Straight Cath
    226584,  # Ileoconduit
    227488,  # GU Irrigant Volume In (negative in official concept)
    227489,  # GU Irrigant/Urine Volume Out
}
GU_IRRIGANT_INPUT_ITEMID = 227488

THORACIC_DRAIN_ITEMIDS = {
    226588,  # Chest Tube #1
    226589,  # Chest Tube #2
    226590,  # L Pleural #1
    226591,  # L Pleural #2
    226592,  # Mediastinal
    226593,  # R Pleural #1
    226595,  # R Pleural #2
    229413,  # Chest Tube #3
    229414,  # Chest Tube #4
}
CHEST_TUBE_PLACED_ITEMID = 225433


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_source_rows(
    stay_ids: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with connect_readonly("cxr_output_component_remediation") as connection:
        output = pd.read_sql_query(
            """
            SELECT
                oe.stay_id,
                oe.charttime,
                oe.itemid,
                oe.value,
                oe.valueuom,
                di.label,
                di.category
            FROM mimiciv_icu.outputevents AS oe
            LEFT JOIN mimiciv_icu.d_items AS di
              ON oe.itemid = di.itemid
            WHERE oe.stay_id = ANY(%s)
              AND lower(coalesce(oe.valueuom, '')) = 'ml'
              AND oe.value BETWEEN 0 AND 100000
            """,
            connection,
            params=(stay_ids,),
        )
        rrt = pd.read_sql_query(
            """
            SELECT stay_id, charttime, dialysis_active, dialysis_type
            FROM mimiciv_derived.rrt
            WHERE stay_id = ANY(%s)
              AND dialysis_active = 1
            """,
            connection,
            params=(stay_ids,),
        )
        chest_tube = pd.read_sql_query(
            """
            SELECT stay_id, starttime, endtime, itemid
            FROM mimiciv_icu.procedureevents
            WHERE stay_id = ANY(%s)
              AND itemid = %s
              AND coalesce(statusdescription, '') <> 'Rewritten'
            """,
            connection,
            params=(stay_ids, CHEST_TUBE_PLACED_ITEMID),
        )
    return output, rrt, chest_tube


def interval_sum(
    group: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    itemids: set[int] | None = None,
    exclude_itemids: set[int] | None = None,
) -> float:
    if group is None:
        return 0.0
    mask = group["charttime"].between(start, end, inclusive="both")
    if itemids is not None:
        mask &= group["itemid"].isin(itemids)
    if exclude_itemids is not None:
        mask &= ~group["itemid"].isin(exclude_itemids)
    return float(group.loc[mask, "value"].sum())


def any_time_in_interval(
    group: pd.DataFrame | None,
    time_column: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> bool:
    if group is None:
        return False
    return bool(group[time_column].between(start, end, inclusive="both").any())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract or locally rebuild exact-interval output components."
    )
    parser.add_argument(
        "--reuse-existing-components",
        action="store_true",
        help=(
            "Rebuild the corrected endpoint from the existing restricted "
            "component snapshot without reconnecting to PostgreSQL."
        ),
    )
    args = parser.parse_args()
    started = time.time()
    source_path = RESTRICTED / "clinical_pairs_primary.parquet"
    prior_balance_path = RESTRICTED / "clinical_pairs_primary_with_fluid_balance.parquet"
    out_path = OUT_RESTRICTED / "interval_output_components.parquet"
    item_summary_path = OUT_RESTRICTED / "interval_output_item_summary.parquet"
    pairs = pd.read_parquet(source_path).copy()
    prior_balance = pd.read_parquet(prior_balance_path)[
        [
            "subject_id",
            "stay_id",
            "dicom_id",
            "followup_dicom_id",
            "interval_fluid_input_ml",
            "interval_fluid_output_ml",
            "interval_net_fluid_balance_ml",
            "interval_net_balance_ml_kg_h",
            "interval_output_ml_kg_h",
        ]
    ].rename(
        columns={
            "interval_fluid_output_ml": "legacy_interval_fluid_output_ml",
            "interval_net_fluid_balance_ml": (
                "legacy_interval_net_fluid_balance_ml"
            ),
            "interval_net_balance_ml_kg_h": (
                "legacy_interval_net_balance_ml_kg_h"
            ),
            "interval_output_ml_kg_h": "legacy_interval_output_ml_kg_h",
        }
    )
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    raw_component_columns = keys + [
        "cxr_time",
        "followup_cxr_time",
        "interval_output_all_rows_ml",
        "interval_urine_output_official_positive_ml",
        "interval_gu_irrigant_input_ml",
        "interval_urine_output_official_net_ml",
        "interval_nonurine_output_ml",
        "interval_thoracic_drain_output_ml",
        "rrt_active_during_interval",
        "chest_tube_placed_during_interval",
        "thoracic_drain_output_positive",
    ]
    if args.reuse_existing_components:
        if not out_path.is_file() or not item_summary_path.is_file():
            raise RuntimeError(
                "Existing restricted component and item-summary snapshots are required."
            )
        existing = pd.read_parquet(out_path)
        missing = sorted(set(raw_component_columns) - set(existing.columns))
        if missing:
            raise RuntimeError(
                f"Existing restricted component snapshot lacks required fields: {missing}"
            )
        result = existing[raw_component_columns].copy()
        item_summary = pd.read_parquet(item_summary_path)
        output_event_rows = int(item_summary["event_rows"].sum())
        extraction_mode = "reuse_existing_restricted_component_snapshot"
    else:
        stay_ids = sorted(pairs["stay_id"].astype(int).unique().tolist())
        output, rrt, chest_tube = fetch_source_rows(stay_ids)
        output_groups = {
            int(stay_id): frame
            for stay_id, frame in output.groupby("stay_id", sort=False)
        }
        rrt_groups = {
            int(stay_id): frame
            for stay_id, frame in rrt.groupby("stay_id", sort=False)
        }
        chest_groups = {
            int(stay_id): frame
            for stay_id, frame in chest_tube.groupby("stay_id", sort=False)
        }

        rows: list[dict[str, object]] = []
        for pair in pairs.itertuples(index=False):
            stay_id = int(pair.stay_id)
            start = pd.Timestamp(pair.cxr_time)
            end = pd.Timestamp(pair.followup_cxr_time)
            output_group = output_groups.get(stay_id)
            all_output = interval_sum(output_group, start, end)
            official_urine_positive = interval_sum(
                output_group,
                start,
                end,
                itemids=URINE_ITEMIDS - {GU_IRRIGANT_INPUT_ITEMID},
            )
            gu_irrigant_in = interval_sum(
                output_group,
                start,
                end,
                itemids={GU_IRRIGANT_INPUT_ITEMID},
            )
            official_urine_net = official_urine_positive - gu_irrigant_in
            nonurine = interval_sum(
                output_group,
                start,
                end,
                exclude_itemids=URINE_ITEMIDS,
            )
            thoracic = interval_sum(
                output_group,
                start,
                end,
                itemids=THORACIC_DRAIN_ITEMIDS,
            )
            rows.append(
                {
                    "subject_id": int(pair.subject_id),
                    "stay_id": stay_id,
                    "dicom_id": pair.dicom_id,
                    "followup_dicom_id": pair.followup_dicom_id,
                    "cxr_time": start,
                    "followup_cxr_time": end,
                    "interval_output_all_rows_ml": all_output,
                    "interval_urine_output_official_positive_ml": official_urine_positive,
                    "interval_gu_irrigant_input_ml": gu_irrigant_in,
                    "interval_urine_output_official_net_ml": official_urine_net,
                    "interval_nonurine_output_ml": nonurine,
                    "interval_thoracic_drain_output_ml": thoracic,
                    "rrt_active_during_interval": any_time_in_interval(
                        rrt_groups.get(stay_id), "charttime", start, end
                    ),
                    "chest_tube_placed_during_interval": any_time_in_interval(
                        chest_groups.get(stay_id), "starttime", start, end
                    ),
                    "thoracic_drain_output_positive": thoracic > 0,
                }
            )
        result = pd.DataFrame(rows)
        output_event_rows = int(len(output))
        extraction_mode = "database_requery"
        (
            output.groupby(["itemid", "label", "category"], dropna=False)
            .agg(event_rows=("value", "size"), total_recorded_ml=("value", "sum"))
            .reset_index()
            .sort_values("total_recorded_ml", ascending=False)
            .to_parquet(item_summary_path, index=False)
        )

    result["interval_fluid_output_ml"] = (
        result["interval_urine_output_official_net_ml"]
        + result["interval_nonurine_output_ml"]
    )
    result = result.merge(prior_balance, on=keys, how="left", validate="one_to_one")
    result = result.merge(
        pairs[keys + ["weight_kg", "interval_hours"]].rename(
            columns={
                "weight_kg": "_normalizer_weight_kg",
                "interval_hours": "_normalizer_interval_hours",
            }
        ),
        on=keys,
        how="left",
        validate="one_to_one",
    )
    result["interval_net_fluid_balance_ml"] = (
        result["interval_fluid_input_ml"] - result["interval_fluid_output_ml"]
    )
    valid_normalizer = (
        result["_normalizer_weight_kg"].between(30, 300)
        & result["_normalizer_interval_hours"].between(6, 168)
    )
    result["interval_net_balance_ml_kg_h"] = (
        result["interval_net_fluid_balance_ml"]
        / (
            result["_normalizer_weight_kg"]
            * result["_normalizer_interval_hours"]
        )
    )
    result.loc[~valid_normalizer, "interval_net_balance_ml_kg_h"] = np.nan
    normalizer = (
        result["_normalizer_weight_kg"]
        * result["_normalizer_interval_hours"]
    )
    result["interval_urine_output_official_ml_kg_h"] = (
        result["interval_urine_output_official_net_ml"] / normalizer
    )
    result["interval_nonurine_output_ml_kg_h"] = (
        result["interval_nonurine_output_ml"] / normalizer
    )
    result["interval_output_ml_kg_h"] = (
        result["interval_fluid_output_ml"] / normalizer
    )
    result["interval_thoracic_drain_output_ml_kg_h"] = (
        result["interval_thoracic_drain_output_ml"] / normalizer
    )
    normalized_columns = [
        "interval_urine_output_official_ml_kg_h",
        "interval_nonurine_output_ml_kg_h",
        "interval_output_ml_kg_h",
        "interval_thoracic_drain_output_ml_kg_h",
    ]
    result.loc[~valid_normalizer, normalized_columns] = np.nan
    result = result.drop(
        columns=["_normalizer_weight_kg", "_normalizer_interval_hours"]
    )
    result["legacy_minus_reextracted_all_output_ml"] = (
        result["legacy_interval_fluid_output_ml"]
        - result["interval_output_all_rows_ml"]
    )
    result["all_output_minus_corrected_output_ml"] = (
        result["interval_output_all_rows_ml"]
        - result["interval_fluid_output_ml"]
    )
    result["expected_irrigant_correction_ml"] = (
        2.0 * result["interval_gu_irrigant_input_ml"]
    )
    result["corrected_minus_legacy_net_balance_ml_kg_h"] = (
        result["interval_net_balance_ml_kg_h"]
        - result["legacy_interval_net_balance_ml_kg_h"]
    )
    max_legacy_reproduction_difference = float(
        result["legacy_minus_reextracted_all_output_ml"].abs().max()
    )
    max_decomposition_difference = float(
        (
            result["interval_fluid_output_ml"]
            - (
                result["interval_urine_output_official_net_ml"]
                + result["interval_nonurine_output_ml"]
            )
        )
        .abs()
        .max()
    )
    max_irrigant_identity_difference = float(
        (
            result["all_output_minus_corrected_output_ml"]
            - result["expected_irrigant_correction_ml"]
        )
        .abs()
        .max()
    )
    if max_legacy_reproduction_difference > 1e-8:
        raise RuntimeError(
            "Re-extracted all-output total does not reproduce the legacy "
            f"extraction: {max_legacy_reproduction_difference}"
        )
    if max_decomposition_difference > 1e-8:
        raise RuntimeError(
            f"Corrected output decomposition failed: {max_decomposition_difference}"
        )
    if max_irrigant_identity_difference > 1e-8:
        raise RuntimeError(
            "Irrigant correction is not exactly twice irrigant-in: "
            f"{max_irrigant_identity_difference}"
        )

    result.to_parquet(out_path, index=False)

    era_path = OUT_RESTRICTED / "temporal_era_mapping.parquet"
    era = pd.read_parquet(era_path)[keys + ["calendar_era"]]
    impact = result.merge(era, on=keys, how="left", validate="one_to_one")
    impact = impact.merge(
        pairs[
            keys
            + [
                "weight_kg",
                "interval_hours",
                "loop_equivalent_between_cxrs",
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    affected = impact["interval_gu_irrigant_input_ml"].gt(0)
    legacy_plausible = (
        impact["weight_kg"].between(30, 300)
        & impact["loop_equivalent_between_cxrs"].between(1, 1000)
        & impact["legacy_interval_net_balance_ml_kg_h"].between(-10, 10)
    )
    corrected_plausible = (
        impact["weight_kg"].between(30, 300)
        & impact["loop_equivalent_between_cxrs"].between(1, 1000)
        & impact["interval_net_balance_ml_kg_h"].between(-10, 10)
    )
    later = impact["calendar_era"].eq("later_from_2014")
    audit = {
        "status": "PASS",
        "definition": {
            "legacy_all_output": (
                "All nonnegative mL-valued outputevents within both CXR "
                "timestamps; retained only to reproduce and diagnose the "
                "superseded endpoint."
            ),
            "official_urine": (
                "MIMIC-IV urine-output item set; GU irrigant input is subtracted "
                "as in the official derived concept."
            ),
            "nonurine": (
                "All mL-valued outputevents excluding every official urine "
                "item ID, including GU irrigant-in 227488."
            ),
            "corrected_total_output": (
                "Official urine net plus nonurine output."
            ),
            "corrected_net_balance": (
                "Recorded interval input minus corrected total output."
            ),
            "thoracic_drain": "Chest-tube, pleural, and mediastinal output item IDs.",
            "rrt": "Any mimiciv_derived.rrt row with dialysis_active=1 within the interval.",
        },
        "source_code": (
            "https://github.com/MIT-LCP/mimic-code/blob/main/"
            "mimic-iv/concepts/measurement/urine_output.sql"
        ),
        "extraction_mode": extraction_mode,
        "pairs": int(len(result)),
        "subjects": int(result["subject_id"].nunique()),
        "output_event_rows": output_event_rows,
        "rrt_active_pairs": int(result["rrt_active_during_interval"].sum()),
        "thoracic_drain_positive_pairs": int(
            result["thoracic_drain_output_positive"].sum()
        ),
        "chest_tube_placed_pairs": int(
            result["chest_tube_placed_during_interval"].sum()
        ),
        "max_absolute_reproduction_difference_ml": (
            max_legacy_reproduction_difference
        ),
        "max_absolute_corrected_decomposition_difference_ml": (
            max_decomposition_difference
        ),
        "max_absolute_irrigant_correction_identity_difference_ml": (
            max_irrigant_identity_difference
        ),
        "irrigant_impact": {
            "all_candidate_pairs_affected": int(affected.sum()),
            "all_candidate_irrigant_input_ml": float(
                impact.loc[affected, "interval_gu_irrigant_input_ml"].sum()
            ),
            "legacy_filtered_later_pairs_affected": int(
                (affected & legacy_plausible & later).sum()
            ),
            "legacy_filtered_later_irrigant_input_ml": float(
                impact.loc[
                    affected & legacy_plausible & later,
                    "interval_gu_irrigant_input_ml",
                ].sum()
            ),
            "corrected_filtered_later_pairs_affected": int(
                (affected & corrected_plausible & later).sum()
            ),
            "corrected_filtered_later_irrigant_input_ml": float(
                impact.loc[
                    affected & corrected_plausible & later,
                    "interval_gu_irrigant_input_ml",
                ].sum()
            ),
            "pairs_reentering_after_corrected_plausibility_filter": int(
                ((~legacy_plausible) & corrected_plausible).sum()
            ),
            "pairs_leaving_after_corrected_plausibility_filter": int(
                (legacy_plausible & (~corrected_plausible)).sum()
            ),
            "legacy_plausible_pairs": int(legacy_plausible.sum()),
            "corrected_plausible_pairs": int(corrected_plausible.sum()),
        },
        "input_sha256": {
            str(source_path.relative_to(PROJECT)): sha256(source_path),
            str(prior_balance_path.relative_to(PROJECT)): sha256(prior_balance_path),
        },
        "output_sha256": {
            str(out_path.relative_to(PROJECT)): sha256(out_path),
            str(item_summary_path.relative_to(PROJECT)): sha256(item_summary_path),
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    audit_path = QA / "interval_output_component_extraction_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
