"""Freeze aggregate study-flow counts for Figure 1 and reporting checklists."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
SCRIPT_DIR = REMEDIATION / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from run_statistical_remediation import load_clinical_frame  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    weak_path = RESTRICTED / "weak_pairs_report_labeled.parquet"
    expert_path = RESTRICTED / "expert_pairs.parquet"
    clinical_all_path = RESTRICTED / "clinical_pairs_all.parquet"
    components_path = (
        REMEDIATION / "data" / "restricted" / "interval_output_components.parquet"
    )
    era_path = RESULTS / "calendar_era_inference_counts.csv"

    weak = pd.read_parquet(weak_path, columns=["subject_id"])
    expert = pd.read_parquet(
        expert_path,
        columns=[
            "subject_id",
            "edema_progression",
            "pleural_effusion_progression",
        ],
    )
    clinical_all = pd.read_parquet(
        clinical_all_path, columns=["subject_id", "stay_id"]
    )
    clinical_subjects = set(clinical_all["subject_id"].astype(int))
    development = weak.loc[
        ~weak["subject_id"].astype(int).isin(clinical_subjects)
    ].copy()
    components = pd.read_parquet(components_path, columns=["subject_id"])
    filtered = load_clinical_frame()
    era = pd.read_csv(era_path).set_index("calendar_era")

    initial_pairs = int(clinical_all["stay_id"].nunique())
    initial_subjects = int(clinical_all["subject_id"].nunique())
    rows = [
        {
            "section": "analytical_role",
            "node_key": "development_candidates",
            "label": "Report-supervised development and tuning candidates",
            "pairs": int(len(development)),
            "patients": int(development["subject_id"].nunique()),
            "detail": "Reference-standard and clinical-cohort subjects excluded.",
        },
        {
            "section": "analytical_role",
            "node_key": "reference_total",
            "label": "Resolvable MS-CXR-T reference-standard pairs",
            "pairs": int(len(expert)),
            "patients": int(expert["subject_id"].nunique()),
            "detail": "No reference label was used for fitting or selection.",
        },
        {
            "section": "analytical_role",
            "node_key": "reference_edema",
            "label": "Reference-standard edema subset",
            "pairs": int(expert["edema_progression"].notna().sum()),
            "patients": int(
                expert.loc[
                    expert["edema_progression"].notna(), "subject_id"
                ].nunique()
            ),
            "detail": "Three-class improving/stable/worsening reference labels.",
        },
        {
            "section": "analytical_role",
            "node_key": "reference_effusion",
            "label": "Reference-standard pleural-effusion subset",
            "pairs": int(expert["pleural_effusion_progression"].notna().sum()),
            "patients": int(
                expert.loc[
                    expert["pleural_effusion_progression"].notna(), "subject_id"
                ].nunique()
            ),
            "detail": "Three-class improving/stable/worsening reference labels.",
        },
        {
            "section": "clinical_filter",
            "node_key": "clinical_initial",
            "label": "Initial first-eligible-pair clinical cohort",
            "pairs": initial_pairs,
            "patients": initial_subjects,
            "detail": "One primary radiograph pair per eligible ICU stay.",
        },
        {
            "section": "clinical_filter",
            "node_key": "clinical_balance_available",
            "label": "Corrected exact-interval balance constructible",
            "pairs": int(len(components)),
            "patients": int(components["subject_id"].nunique()),
            "detail": "Corrected input and output components available.",
        },
        {
            "section": "clinical_filter",
            "node_key": "clinical_after_plausibility",
            "label": "After weight, dose, and normalized-balance filters",
            "pairs": int(len(filtered)),
            "patients": int(filtered["subject_id"].nunique()),
            "detail": "Corrected net-balance endpoint used.",
        },
    ]
    for node_key, era_key, label, detail in [
        (
            "calendar_discovery",
            "discovery_through_2013",
            "Unambiguous earlier period",
            "Latest possible original year <=2013; adjusted era-stratified comparison.",
        ),
        (
            "calendar_ambiguous",
            "ambiguous_2013_2014_boundary",
            "Boundary-crossing period",
            "Crosses 2013/2014; count only, excluded from inference.",
        ),
        (
            "calendar_later",
            "later_from_2014",
            "Unambiguous later period",
            "Earliest possible original year >=2014; primary analysis.",
        ),
    ]:
        row = era.loc[era_key]
        rows.append(
            {
                "section": "calendar_partition",
                "node_key": node_key,
                "label": label,
                "pairs": int(row["n"]),
                "patients": int(row["subjects"]),
                "detail": detail,
            }
        )
    output = pd.DataFrame(rows)
    output_path = RESULTS / "study_flow_counts.csv"
    output.to_csv(output_path, index=False)

    partition_sum = int(
        output.loc[
            output["section"].eq("calendar_partition"), "pairs"
        ].sum()
    )
    checks = {
        "development_candidates_is_37975": len(development) == 37975,
        "reference_total_is_1045": len(expert) == 1045,
        "clinical_initial_is_2719": initial_pairs == 2719,
        "corrected_components_cover_initial_pairs": len(components)
        == initial_pairs,
        "filtered_pairs_is_2674": len(filtered) == 2674,
        "calendar_partition_sums_to_filtered": partition_sum == len(filtered),
        "node_keys_unique": bool(not output["node_key"].duplicated().any()),
    }
    audit = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "privacy": "Aggregate counts only; no row-level identifiers.",
        "inputs": {
            str(path.relative_to(PROJECT)).replace("\\", "/"): sha256(path)
            for path in [
                weak_path,
                expert_path,
                clinical_all_path,
                components_path,
                era_path,
            ]
        },
        "outputs": {
            "remediation_20260725/results/study_flow_counts.csv": sha256(
                output_path
            )
        },
    }
    audit_path = QA / "study_flow_counts_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not all(checks.values()):
        raise RuntimeError(f"Study-flow QA failed: {checks}")
    print(output.to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
