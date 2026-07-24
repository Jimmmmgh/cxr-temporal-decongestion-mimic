from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from db_utils import connect_readonly


ROOT = Path(__file__).resolve().parents[1]
SQL = ROOT / "sql" / "clinical_cohort.sql"
DATA_ROOT = Path(os.environ.get("MIMIC_CXR_ROOT", ROOT.parents[1] / "MIMIC-CXR-JPG-2.1.0"))
RESTRICTED = ROOT / "data" / "restricted"
QA = ROOT / "qa"


def image_path(subject_id: int, study_id: int, dicom_id: str) -> str:
    subject = str(int(subject_id))
    return f"files/p{subject[:2]}/p{subject}/s{int(study_id)}/{dicom_id}.jpg"


def query_subset(connection, sql: str, ids: list[int]) -> pd.DataFrame:
    return pd.read_sql_query(sql, connection, params=(ids,))


def grouped(frame: pd.DataFrame, key: str) -> dict[int, pd.DataFrame]:
    return {int(value): part.sort_values(part.columns[1]) for value, part in frame.groupby(key)}


def ventilation_at(frame: pd.DataFrame | None, timestamp: pd.Timestamp) -> str | None:
    if frame is None or frame.empty:
        return None
    active = frame.loc[(frame["starttime"] <= timestamp) & (frame["endtime"] > timestamp)]
    if active.empty:
        return None
    priority = {
        "InvasiveVent": 1,
        "Tracheostomy": 2,
        "NonInvasiveVent": 3,
        "HFNC": 4,
        "SupplementalOxygen": 5,
    }
    return min(active["ventilation_status"].astype(str), key=lambda x: priority.get(x, 9))


def support_level(status: str | None) -> int:
    if status in {"InvasiveVent", "Tracheostomy"}:
        return 4
    if status in {"NonInvasiveVent", "HFNC"}:
        return 3
    if status == "SupplementalOxygen":
        return 2
    return 1


def enrich(connection, cohort: pd.DataFrame) -> pd.DataFrame:
    stay_ids = sorted(cohort["stay_id"].astype(int).unique().tolist())
    hadm_ids = sorted(cohort["hadm_id"].astype(int).unique().tolist())
    subject_ids = sorted(cohort["subject_id"].astype(int).unique().tolist())
    weights = query_subset(
        connection,
        "select stay_id,starttime,endtime,weight,weight_type from mimiciv_derived.weight_durations where stay_id = any(%s)",
        stay_ids,
    )
    urine = query_subset(
        connection,
        "select stay_id,charttime,urineoutput from mimiciv_derived.urine_output where stay_id = any(%s)",
        stay_ids,
    )
    chemistry = query_subset(
        connection,
        "select hadm_id,charttime,bun,creatinine from mimiciv_derived.chemistry where hadm_id = any(%s) and creatinine is not null",
        hadm_ids,
    )
    vitals = query_subset(
        connection,
        "select stay_id,charttime,heart_rate,mbp,resp_rate,spo2 from mimiciv_derived.vitalsign where stay_id = any(%s)",
        stay_ids,
    )
    ventilation = query_subset(
        connection,
        "select stay_id,starttime,endtime,ventilation_status from mimiciv_derived.ventilation where stay_id = any(%s)",
        stay_ids,
    )
    admissions = query_subset(
        connection,
        "select subject_id,hadm_id,admittime,dischtime from mimiciv_hosp.admissions where subject_id = any(%s)",
        subject_ids,
    )
    wg = grouped(weights, "stay_id") if not weights.empty else {}
    ug = grouped(urine, "stay_id") if not urine.empty else {}
    cg = grouped(chemistry, "hadm_id") if not chemistry.empty else {}
    vg = grouped(vitals, "stay_id") if not vitals.empty else {}
    ventg = grouped(ventilation, "stay_id") if not ventilation.empty else {}
    ag = grouped(admissions, "subject_id") if not admissions.empty else {}

    records: list[dict[str, object]] = []
    for row in cohort.itertuples(index=False):
        loop_time = pd.Timestamp(row.first_loop_time)
        followup_time = pd.Timestamp(row.followup_cxr_time)
        weight_kg = np.nan
        w = wg.get(int(row.stay_id))
        if w is not None:
            valid = w.loc[(w["starttime"] <= loop_time) & (w["endtime"] >= loop_time)]
            if not valid.empty:
                weight_kg = float(valid.sort_values("starttime").iloc[-1]["weight"])
        urine_24h = np.nan
        u = ug.get(int(row.stay_id))
        if u is not None:
            valid = u.loc[
                (u["charttime"] > loop_time)
                & (u["charttime"] <= loop_time + pd.Timedelta(hours=24))
            ]
            if not valid.empty:
                urine_24h = float(valid["urineoutput"].sum())
        baseline_bun = baseline_creatinine = followup_bun = followup_creatinine = np.nan
        c = cg.get(int(row.hadm_id))
        if c is not None:
            before = c.loc[
                (c["charttime"] >= loop_time - pd.Timedelta(hours=24))
                & (c["charttime"] <= loop_time)
            ]
            if not before.empty:
                selected = before.sort_values("charttime").iloc[-1]
                baseline_bun = selected["bun"]
                baseline_creatinine = selected["creatinine"]
            after = c.loc[
                (c["charttime"] >= loop_time + pd.Timedelta(hours=18))
                & (c["charttime"] <= loop_time + pd.Timedelta(hours=36))
            ].copy()
            if not after.empty:
                after["distance"] = (
                    after["charttime"] - (loop_time + pd.Timedelta(hours=24))
                ).abs()
                selected = after.sort_values("distance").iloc[0]
                followup_bun = selected["bun"]
                followup_creatinine = selected["creatinine"]
        vital_values = {
            "heart_rate_mean_6h": np.nan,
            "mbp_mean_6h": np.nan,
            "resp_rate_mean_6h": np.nan,
            "spo2_mean_6h": np.nan,
        }
        v = vg.get(int(row.stay_id))
        if v is not None:
            valid = v.loc[
                (v["charttime"] >= loop_time - pd.Timedelta(hours=6))
                & (v["charttime"] <= loop_time)
            ]
            if not valid.empty:
                for source, target in [
                    ("heart_rate", "heart_rate_mean_6h"),
                    ("mbp", "mbp_mean_6h"),
                    ("resp_rate", "resp_rate_mean_6h"),
                    ("spo2", "spo2_mean_6h"),
                ]:
                    vital_values[target] = valid[source].mean()
        vent = ventg.get(int(row.stay_id))
        baseline_status = ventilation_at(vent, loop_time)
        followup_status = ventilation_at(vent, followup_time)
        baseline_level = support_level(baseline_status)
        followup_level = support_level(followup_status)
        readmission_30d = 0
        a = ag.get(int(row.subject_id))
        if a is not None and pd.notna(row.dischtime):
            future = a.loc[a["admittime"] > pd.Timestamp(row.dischtime)]
            if not future.empty:
                readmission_30d = int(
                    future["admittime"].min()
                    <= pd.Timestamp(row.dischtime) + pd.Timedelta(days=30)
                )
        urine_kg = urine_24h / weight_kg if weight_kg and np.isfinite(weight_kg) else np.nan
        dose = float(row.loop_equivalent_between_cxrs)
        records.append(
            {
                "weight_kg": weight_kg,
                "urine_output_24h_ml": urine_24h,
                "urine_output_24h_ml_kg": urine_kg,
                "urine_efficiency_ml_kg_mg": urine_kg / dose if dose > 0 else np.nan,
                "baseline_bun": baseline_bun,
                "baseline_creatinine": baseline_creatinine,
                "followup_bun": followup_bun,
                "followup_creatinine": followup_creatinine,
                "creatinine_change": followup_creatinine - baseline_creatinine,
                **vital_values,
                "baseline_ventilation_status": baseline_status,
                "followup_ventilation_status": followup_status,
                "baseline_support_level": baseline_level,
                "followup_support_level": followup_level,
                "respiratory_deescalation": int(followup_level < baseline_level),
                "readmission_30d": readmission_30d,
            }
        )
    return pd.concat([cohort.reset_index(drop=True), pd.DataFrame.from_records(records)], axis=1)


def main() -> None:
    connection = connect_readonly("cxr_decongestion_clinical_extract")
    try:
        cohort = pd.read_sql_query(SQL.read_text(encoding="utf-8"), connection)
        cohort = enrich(connection, cohort)
    finally:
        connection.close()
    cohort["image_relative_path"] = [
        image_path(subject, study, dicom)
        for subject, study, dicom in zip(
            cohort["subject_id"], cohort["study_id"], cohort["dicom_id"]
        )
    ]
    cohort["followup_image_relative_path"] = [
        image_path(subject, study, dicom)
        for subject, study, dicom in zip(
            cohort["subject_id"],
            cohort["followup_study_id"],
            cohort["followup_dicom_id"],
        )
    ]
    missing = 0
    for column in ["image_relative_path", "followup_image_relative_path"]:
        missing += int(
            (~cohort[column].map(lambda value: (DATA_ROOT / value).is_file())).sum()
        )
    if missing:
        raise FileNotFoundError(f"Clinical cohort has {missing} missing JPG references.")
    RESTRICTED.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(RESTRICTED / "clinical_pairs_all.parquet", index=False)
    primary = cohort.loc[cohort["pair_rank"].eq(1)].copy()
    primary.to_parquet(RESTRICTED / "clinical_pairs_primary.parquet", index=False)
    audit = {
        "status": "PASS",
        "all_pairs": int(len(cohort)),
        "all_subjects": int(cohort["subject_id"].nunique()),
        "all_stays": int(cohort["stay_id"].nunique()),
        "primary_pairs": int(len(primary)),
        "primary_subjects": int(primary["subject_id"].nunique()),
        "primary_stays": int(primary["stay_id"].nunique()),
        "primary_edema_pairs": int(primary["edema"].eq(1).sum()),
        "primary_effusion_pairs": int(primary["pleural_effusion"].eq(1).sum()),
        "primary_urine_efficiency_nonmissing": int(
            primary["urine_efficiency_ml_kg_mg"].notna().sum()
        ),
        "primary_creatinine_change_nonmissing": int(
            primary["creatinine_change"].notna().sum()
        ),
        "primary_respiratory_deescalations": int(
            primary["respiratory_deescalation"].sum()
        ),
        "missing_images": missing,
    }
    if audit["primary_subjects"] < 1500:
        raise AssertionError("Clinical-validity cohort failed the frozen subject-count gate.")
    (QA / "clinical_cohort_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
