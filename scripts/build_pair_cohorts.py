from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from db_utils import connect_readonly


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("MIMIC_CXR_ROOT", ROOT.parents[1] / "MIMIC-CXR-JPG-2.1.0"))
RESTRICTED = ROOT / "data" / "restricted"
QA = ROOT / "qa"
RANDOM_SEED = 20260722


def image_path(subject_id: int, study_id: int, dicom_id: str) -> str:
    subject = str(int(subject_id))
    return f"files/p{subject[:2]}/p{subject}/s{int(study_id)}/{dicom_id}.jpg"


def deterministic_partition(subject_id: int) -> str:
    digest = hashlib.sha256(f"{RANDOM_SEED}:{int(subject_id)}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "validation" if value < 0.15 else "development"


def weak_class(previous: pd.Series, current: pd.Series) -> pd.Series:
    previous_positive = previous.eq(1)
    current_positive = current.eq(1)
    valid = previous.ne(-1) & current.ne(-1) & (previous_positive | current_positive)
    labels = np.select(
        [
            valid & previous_positive & ~current_positive,
            valid & previous_positive & current_positive,
            valid & ~previous_positive & current_positive,
        ],
        ["improving", "stable", "worsening"],
        default=None,
    )
    return pd.Series(labels, index=previous.index, dtype="string")


def load_expert() -> pd.DataFrame:
    connection = connect_readonly("cxr_decongestion_expert_extract")
    try:
        expert = pd.read_sql_query(
            "select * from mimiciv_cxr.temporal_image_classification", connection
        )
    finally:
        connection.close()
    expert["current_relative_path"] = "files/" + expert["dicom_id"].str.strip("/") + ".jpg"
    expert["previous_relative_path"] = (
        "files/" + expert["previous_dicom_id"].str.strip("/") + ".jpg"
    )
    expert["dicom_id"] = expert["dicom_id"].str.split("/").str[-1]
    expert["previous_dicom_id"] = expert["previous_dicom_id"].str.split("/").str[-1]
    return expert


def main() -> None:
    RESTRICTED.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(DATA_ROOT / "mimic-cxr-2.0.0-metadata.csv.gz")
    labels = pd.read_csv(DATA_ROOT / "mimic-cxr-2.0.0-chexpert.csv.gz")
    split = pd.read_csv(
        DATA_ROOT / "mimic-cxr-2.0.0-split.csv.gz", usecols=["dicom_id", "split"]
    )
    expert = load_expert()

    view_lookup = metadata[["dicom_id", "ViewPosition"]].drop_duplicates("dicom_id")
    expert = expert.merge(
        view_lookup.rename(columns={"ViewPosition": "current_view"}),
        on="dicom_id",
        how="left",
        validate="many_to_one",
    ).merge(
        view_lookup.rename(
            columns={"dicom_id": "previous_dicom_id", "ViewPosition": "previous_view"}
        ),
        on="previous_dicom_id",
        how="left",
        validate="many_to_one",
    )
    expert["same_view"] = expert["current_view"].eq(expert["previous_view"])
    expert["current_exists"] = expert["current_relative_path"].map(
        lambda value: (DATA_ROOT / value).is_file()
    )
    expert["previous_exists"] = expert["previous_relative_path"].map(
        lambda value: (DATA_ROOT / value).is_file()
    )
    expert["all_images_exist"] = expert["current_exists"] & expert["previous_exists"]
    if not expert["all_images_exist"].all():
        raise FileNotFoundError("One or more expert-benchmark JPGs are missing.")

    frontal = metadata.loc[metadata["ViewPosition"].isin(["AP", "PA"])].copy()
    frontal["view_priority"] = frontal["ViewPosition"].map({"AP": 1, "PA": 2})
    frontal = (
        frontal.sort_values(["study_id", "view_priority", "dicom_id"])
        .drop_duplicates("study_id")
        .copy()
    )
    date = frontal["StudyDate"].astype("Int64").astype(str).str.zfill(8)
    time = (
        pd.to_numeric(frontal["StudyTime"], errors="coerce")
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(6)
        .str[:6]
    )
    frontal["cxr_time"] = pd.to_datetime(
        date + time, format="%Y%m%d%H%M%S", errors="coerce"
    )
    frontal = frontal.dropna(subset=["cxr_time"]).merge(
        labels, on=["subject_id", "study_id"], how="left", validate="one_to_one"
    )
    frontal = frontal.merge(split, on="dicom_id", how="left", validate="one_to_one")
    frontal["image_relative_path"] = [
        image_path(subject, study, dicom)
        for subject, study, dicom in zip(
            frontal["subject_id"], frontal["study_id"], frontal["dicom_id"]
        )
    ]
    frontal = frontal.sort_values(["subject_id", "cxr_time", "study_id"]).reset_index(
        drop=True
    )
    shift_columns = [
        "study_id",
        "dicom_id",
        "cxr_time",
        "ViewPosition",
        "image_relative_path",
        "Edema",
        "Pleural Effusion",
        "Support Devices",
    ]
    for column in shift_columns:
        frontal[f"previous_{column}"] = frontal.groupby("subject_id")[column].shift(1)
    frontal["interval_hours"] = (
        frontal["cxr_time"] - frontal["previous_cxr_time"]
    ).dt.total_seconds() / 3600
    expert_subjects = set(expert["subject_id"].astype(int))
    eligible = frontal.loc[
        frontal["interval_hours"].between(6, 168, inclusive="both")
        & frontal["ViewPosition"].eq(frontal["previous_ViewPosition"])
        & ~frontal["subject_id"].isin(expert_subjects)
    ].copy()
    eligible["edema_class"] = weak_class(eligible["previous_Edema"], eligible["Edema"])
    eligible["effusion_class"] = weak_class(
        eligible["previous_Pleural Effusion"], eligible["Pleural Effusion"]
    )
    eligible["partition"] = eligible["subject_id"].map(deterministic_partition)
    eligible["same_support_device_label"] = eligible["Support Devices"].fillna(0).eq(
        eligible["previous_Support Devices"].fillna(0)
    )
    keep = [
        "subject_id",
        "study_id",
        "dicom_id",
        "image_relative_path",
        "cxr_time",
        "ViewPosition",
        "previous_study_id",
        "previous_dicom_id",
        "previous_image_relative_path",
        "previous_cxr_time",
        "previous_ViewPosition",
        "interval_hours",
        "Edema",
        "previous_Edema",
        "Pleural Effusion",
        "previous_Pleural Effusion",
        "Support Devices",
        "previous_Support Devices",
        "same_support_device_label",
        "edema_class",
        "effusion_class",
        "partition",
        "split",
    ]
    weak = eligible[keep].copy()
    weak.to_parquet(RESTRICTED / "weak_pairs.parquet", index=False)
    expert.to_parquet(RESTRICTED / "expert_pairs.parquet", index=False)

    audit = {
        "status": "PASS",
        "weak_candidate_pairs": int(len(weak)),
        "weak_subjects": int(weak["subject_id"].nunique()),
        "expert_rows": int(len(expert)),
        "expert_subjects": int(expert["subject_id"].nunique()),
        "expert_subject_overlap_with_weak": int(
            len(set(weak["subject_id"].astype(int)) & expert_subjects)
        ),
        "weak_class_counts": {
            "edema": weak["edema_class"].value_counts(dropna=True).to_dict(),
            "pleural_effusion": weak["effusion_class"].value_counts(dropna=True).to_dict(),
        },
        "expert_class_counts": {
            "edema": expert["edema_progression"].value_counts(dropna=True).to_dict(),
            "pleural_effusion": expert["pleural_effusion_progression"]
            .value_counts(dropna=True)
            .to_dict(),
        },
        "expert_same_view_rows": int(expert["same_view"].sum()),
        "missing_expert_images": int((~expert["all_images_exist"]).sum()),
        "random_seed": RANDOM_SEED,
    }
    if audit["expert_subject_overlap_with_weak"] != 0:
        raise AssertionError("Expert subjects leaked into weak-label development data.")
    (QA / "pair_cohort_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
