"""Recover defensible original-calendar-year intervals for clinical CXR pairs.

MIMIC-IV shifts dates independently for each subject. ``anchor_year_group``
describes the original range corresponding to ``anchor_year``; therefore an
event's possible original years are recovered by adding the shifted-year
offset to both group bounds. Pairs whose interval straddles the 2013/2014
analysis boundary are labelled ambiguous and are not forced into either era.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
OUT_RESTRICTED = REMEDIATION / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
for directory in (OUT_RESTRICTED, RESULTS, QA):
    directory.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT / "scripts"))
from db_utils import connect_readonly  # noqa: E402


GROUP_PATTERN = re.compile(r"^\s*(\d{4})\s*[-–]\s*(\d{4})\s*$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_group(value: str) -> tuple[int, int]:
    match = GROUP_PATTERN.match(str(value))
    if not match:
        raise ValueError(f"Unexpected anchor_year_group: {value!r}")
    return int(match.group(1)), int(match.group(2))


def main() -> None:
    scored_path = (
        RESTRICTED
        / "clinical_pairs_scored_biovilt_report_clinicalholdout.parquet"
    )
    scored = pd.read_parquet(scored_path).copy()
    subjects = sorted(scored["subject_id"].astype(int).unique().tolist())
    with connect_readonly("cxr_temporal_era_remediation") as connection:
        patients = pd.read_sql_query(
            """
            SELECT subject_id, anchor_year, anchor_year_group
            FROM mimiciv_hosp.patients
            WHERE subject_id = ANY(%s)
            """,
            connection,
            params=(subjects,),
        )

    if patients["subject_id"].duplicated().any():
        raise RuntimeError("Duplicate subject_id in MIMIC-IV patients table")
    missing_subjects = sorted(set(subjects) - set(patients["subject_id"].astype(int)))
    if missing_subjects:
        raise RuntimeError(f"Missing patients rows for {len(missing_subjects)} subjects")

    keys = [
        "subject_id",
        "stay_id",
        "dicom_id",
        "followup_dicom_id",
        "cxr_time",
        "followup_cxr_time",
        "anchor_year_group",
    ]
    frame = scored[keys].merge(
        patients.rename(columns={"anchor_year_group": "db_anchor_year_group"}),
        on="subject_id",
        how="left",
        validate="many_to_one",
    )
    mismatch = (
        frame["anchor_year_group"].astype(str)
        != frame["db_anchor_year_group"].astype(str)
    )
    if mismatch.any():
        raise RuntimeError(
            f"Parquet/database anchor_year_group mismatch in {int(mismatch.sum())} rows"
        )

    bounds = frame["db_anchor_year_group"].map(parse_group)
    frame["anchor_group_lower"] = bounds.map(lambda pair: pair[0])
    frame["anchor_group_upper"] = bounds.map(lambda pair: pair[1])
    frame["cxr_shifted_year"] = pd.to_datetime(frame["cxr_time"]).dt.year
    frame["followup_shifted_year"] = pd.to_datetime(
        frame["followup_cxr_time"]
    ).dt.year
    frame["cxr_original_year_lower"] = (
        frame["anchor_group_lower"]
        + frame["cxr_shifted_year"]
        - frame["anchor_year"]
    )
    frame["cxr_original_year_upper"] = (
        frame["anchor_group_upper"]
        + frame["cxr_shifted_year"]
        - frame["anchor_year"]
    )
    frame["followup_original_year_lower"] = (
        frame["anchor_group_lower"]
        + frame["followup_shifted_year"]
        - frame["anchor_year"]
    )
    frame["followup_original_year_upper"] = (
        frame["anchor_group_upper"]
        + frame["followup_shifted_year"]
        - frame["anchor_year"]
    )
    frame["pair_original_year_lower"] = frame[
        ["cxr_original_year_lower", "followup_original_year_lower"]
    ].min(axis=1)
    frame["pair_original_year_upper"] = frame[
        ["cxr_original_year_upper", "followup_original_year_upper"]
    ].max(axis=1)
    frame["calendar_era"] = "ambiguous_2013_2014_boundary"
    frame.loc[frame["pair_original_year_upper"].le(2013), "calendar_era"] = (
        "discovery_through_2013"
    )
    frame.loc[frame["pair_original_year_lower"].ge(2014), "calendar_era"] = (
        "later_from_2014"
    )

    out_columns = [
        "subject_id",
        "stay_id",
        "dicom_id",
        "followup_dicom_id",
        "anchor_year",
        "db_anchor_year_group",
        "cxr_original_year_lower",
        "cxr_original_year_upper",
        "followup_original_year_lower",
        "followup_original_year_upper",
        "pair_original_year_lower",
        "pair_original_year_upper",
        "calendar_era",
    ]
    out_path = OUT_RESTRICTED / "temporal_era_mapping.parquet"
    frame[out_columns].to_parquet(out_path, index=False)

    summary = (
        frame.groupby("calendar_era", dropna=False)
        .agg(
            pairs=("dicom_id", "size"),
            subjects=("subject_id", "nunique"),
            minimum_possible_year=("pair_original_year_lower", "min"),
            maximum_possible_year=("pair_original_year_upper", "max"),
        )
        .reset_index()
        .sort_values("calendar_era")
    )
    summary_path = RESULTS / "temporal_era_counts.csv"
    summary.to_csv(summary_path, index=False)

    audit = {
        "status": "PASS",
        "method": (
            "Original-year interval = anchor_year_group bounds + "
            "(shifted event year - anchor_year); pairs straddling the "
            "2013/2014 boundary are ambiguous."
        ),
        "source_rows": int(len(scored)),
        "source_subjects": int(scored["subject_id"].nunique()),
        "anchor_year_missing": int(frame["anchor_year"].isna().sum()),
        "anchor_group_mismatches": int(mismatch.sum()),
        "era_counts": summary.to_dict(orient="records"),
        "input_sha256": {
            str(scored_path.relative_to(PROJECT)): sha256(scored_path)
        },
        "output_sha256": {
            str(out_path.relative_to(PROJECT)): sha256(out_path),
            str(summary_path.relative_to(PROJECT)): sha256(summary_path),
        },
    }
    audit_path = QA / "temporal_era_mapping_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
