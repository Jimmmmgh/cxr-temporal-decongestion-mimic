"""Derive exact between-radiograph ICU fluid input/output balance."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
QA = ROOT / "qa"
sys.path.insert(0, str(ROOT / "scripts"))
from db_utils import connect_readonly  # noqa: E402


def fetch_events(stay_ids: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    with connect_readonly("interval_fluid_balance") as connection:
        inputs = pd.read_sql_query(
            """
            SELECT stay_id, starttime, endtime, amount
            FROM mimiciv_icu.inputevents
            WHERE stay_id = ANY(%s)
              AND lower(coalesce(amountuom, '')) = 'ml'
              AND amount BETWEEN 0 AND 100000
              AND coalesce(statusdescription, '') <> 'Rewritten'
            """,
            connection,
            params=(stay_ids,),
        )
        outputs = pd.read_sql_query(
            """
            SELECT stay_id, charttime, value
            FROM mimiciv_icu.outputevents
            WHERE stay_id = ANY(%s)
              AND lower(coalesce(valueuom, '')) = 'ml'
              AND value BETWEEN 0 AND 100000
            """,
            connection,
            params=(stay_ids,),
        )
    return inputs, outputs


def proportional_input(group: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    event_start = group["starttime"].to_numpy(dtype="datetime64[ns]")
    event_end = group["endtime"].fillna(group["starttime"]).to_numpy(dtype="datetime64[ns]")
    window_start = np.datetime64(start)
    window_end = np.datetime64(end)
    duration = (event_end - event_start) / np.timedelta64(1, "s")
    overlap_start = np.maximum(event_start, window_start)
    overlap_end = np.minimum(event_end, window_end)
    overlap = np.maximum((overlap_end - overlap_start) / np.timedelta64(1, "s"), 0)
    instantaneous = duration <= 0
    fraction = np.zeros(len(group), dtype=float)
    fraction[~instantaneous] = overlap[~instantaneous] / duration[~instantaneous]
    fraction[instantaneous] = (
        (event_start[instantaneous] >= window_start) & (event_start[instantaneous] <= window_end)
    ).astype(float)
    return float(np.sum(group["amount"].to_numpy(dtype=float) * np.clip(fraction, 0, 1)))


def main() -> None:
    started = time.time()
    pairs = pd.read_parquet(RESTRICTED / "clinical_pairs_primary.parquet").copy()
    inputs, outputs = fetch_events(sorted(pairs["stay_id"].astype(int).unique().tolist()))
    input_groups = {int(key): value for key, value in inputs.groupby("stay_id", sort=False)}
    output_groups = {int(key): value for key, value in outputs.groupby("stay_id", sort=False)}

    interval_input = []
    interval_output = []
    for row in pairs.itertuples(index=False):
        stay_id = int(row.stay_id)
        start = pd.Timestamp(row.cxr_time)
        end = pd.Timestamp(row.followup_cxr_time)
        input_group = input_groups.get(stay_id)
        output_group = output_groups.get(stay_id)
        total_input = proportional_input(input_group, start, end) if input_group is not None else 0.0
        if output_group is None:
            total_output = 0.0
        else:
            mask = output_group["charttime"].between(start, end, inclusive="both")
            total_output = float(output_group.loc[mask, "value"].sum())
        interval_input.append(total_input)
        interval_output.append(total_output)

    pairs["interval_fluid_input_ml"] = interval_input
    pairs["interval_fluid_output_ml"] = interval_output
    pairs["interval_net_fluid_balance_ml"] = (
        pairs["interval_fluid_input_ml"] - pairs["interval_fluid_output_ml"]
    )
    valid_weight = pairs["weight_kg"].between(30, 300)
    valid_hours = pairs["interval_hours"].between(6, 168)
    pairs["interval_net_balance_ml_kg_h"] = np.where(
        valid_weight & valid_hours,
        pairs["interval_net_fluid_balance_ml"] / pairs["weight_kg"] / pairs["interval_hours"],
        np.nan,
    )
    pairs["interval_output_ml_kg_h"] = np.where(
        valid_weight & valid_hours,
        pairs["interval_fluid_output_ml"] / pairs["weight_kg"] / pairs["interval_hours"],
        np.nan,
    )
    pairs.to_parquet(RESTRICTED / "clinical_pairs_primary_with_fluid_balance.parquet", index=False)

    audit = {
        "status": "PASS",
        "primary_pairs": int(len(pairs)),
        "input_event_rows": int(len(inputs)),
        "output_event_rows": int(len(outputs)),
        "net_balance_nonmissing": int(pairs["interval_net_balance_ml_kg_h"].notna().sum()),
        "net_balance_median_ml_kg_h": float(pairs["interval_net_balance_ml_kg_h"].median()),
        "net_balance_iqr_ml_kg_h": [
            float(pairs["interval_net_balance_ml_kg_h"].quantile(0.25)),
            float(pairs["interval_net_balance_ml_kg_h"].quantile(0.75)),
        ],
        "elapsed_seconds": round(time.time() - started, 3),
        "definition": "Proportional mL input minus all recorded mL output between CXR timestamps, normalized by kg and hour.",
    }
    QA.mkdir(parents=True, exist_ok=True)
    (QA / "interval_fluid_balance_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
