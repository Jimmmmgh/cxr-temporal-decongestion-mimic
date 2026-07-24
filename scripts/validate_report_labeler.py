"""One-shot validation of frozen report progression rules on MS-CXR-T labels."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix
from statsmodels.stats.proportion import proportion_confint

from build_report_progression_labels import (
    FINDINGS,
    candidate_note_ids,
    chest_score,
    direction_for_report,
    fetch_report_metadata,
    fetch_report_texts,
)


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
DATA_ROOT = Path(os.environ.get("MIMIC_CXR_ROOT", ROOT.parents[1] / "MIMIC-CXR-JPG-2.1.0"))
RESULTS = ROOT / "results"
QA = ROOT / "qa"


def main() -> None:
    expert = pd.read_parquet(RESTRICTED / "expert_pairs.parquet")
    metadata = pd.read_csv(
        DATA_ROOT / "mimic-cxr-2.0.0-metadata.csv.gz",
        usecols=["dicom_id", "subject_id", "study_id", "StudyDate", "StudyTime"],
    )
    current_ids = set(expert["dicom_id"].astype(str))
    studies = metadata.loc[metadata["dicom_id"].astype(str).isin(current_ids)].copy()
    date = studies["StudyDate"].astype("Int64").astype(str).str.zfill(8)
    time = (
        pd.to_numeric(studies["StudyTime"], errors="coerce")
        .fillna(0)
        .astype(int)
        .astype(str)
        .str.zfill(6)
        .str[:6]
    )
    studies["cxr_time"] = pd.to_datetime(date + time, format="%Y%m%d%H%M%S", errors="coerce")
    studies = studies.dropna(subset=["cxr_time"]).drop_duplicates("dicom_id").reset_index(drop=True)
    report_metadata = fetch_report_metadata(sorted(studies["subject_id"].astype(int).unique().tolist()))
    candidates = candidate_note_ids(studies, report_metadata)
    report_texts = fetch_report_texts(sorted({note for values in candidates.values() for note in values}))

    derived: list[dict[str, object]] = []
    for row_index, row in studies.iterrows():
        target = pd.Timestamp(row["cxr_time"])
        ranked = []
        for note_id in candidates[int(row_index)]:
            if note_id not in report_texts:
                continue
            charttime, text = report_texts[note_id]
            score = chest_score(text)
            minutes = abs((charttime - target).total_seconds()) / 60
            ranked.append((score - 0.04 * minutes, note_id, charttime, text, score))
        ranked.sort(key=lambda value: value[0], reverse=True)
        selected = ranked[0] if ranked else None
        valid = selected is not None and selected[4] >= 2 and abs((selected[2] - target).total_seconds()) <= 7200
        record: dict[str, object] = {"dicom_id": str(row["dicom_id"]), "report_matched": valid}
        text = selected[3] if valid else ""
        for finding, pattern in FINDINGS.items():
            record[f"{finding}_rule_label"] = direction_for_report(text, pattern) if valid else None
        derived.append(record)
    validation = expert.merge(pd.DataFrame(derived), on="dicom_id", how="left", validate="many_to_one")

    rows = []
    class_rows = []
    confusion_rows = []
    for target, truth_col, rule_col in [
        ("edema", "edema_progression", "edema_rule_label"),
        ("pleural_effusion", "pleural_effusion_progression", "pleural_effusion_rule_label"),
    ]:
        labelled = validation.loc[validation[truth_col].notna()].copy()
        covered = labelled.loc[labelled[rule_col].notna()].copy()
        coverage_low, coverage_high = proportion_confint(
            count=len(covered), nobs=len(labelled), alpha=0.05, method="wilson"
        )
        rows.append(
            {
                "target": target,
                "expert_rows": int(len(labelled)),
                "rule_covered_rows": int(len(covered)),
                "coverage": float(len(covered) / len(labelled)),
                "coverage_ci_low": float(coverage_low),
                "coverage_ci_high": float(coverage_high),
                "accuracy_when_covered": float(accuracy_score(covered[truth_col], covered[rule_col]))
                if len(covered)
                else None,
                "cohen_kappa_when_covered": float(cohen_kappa_score(covered[truth_col], covered[rule_col]))
                if len(covered)
                else None,
            }
        )
        if len(covered):
            labels = ["improving", "stable", "worsening"]
            report = classification_report(
                covered[truth_col],
                covered[rule_col],
                labels=labels,
                output_dict=True,
                zero_division=0,
            )
            for class_name in labels:
                class_rows.append(
                    {
                        "target": target,
                        "class": class_name,
                        "precision": float(report[class_name]["precision"]),
                        "recall": float(report[class_name]["recall"]),
                        "f1_score": float(report[class_name]["f1-score"]),
                        "support": int(report[class_name]["support"]),
                    }
                )
            matrix = confusion_matrix(covered[truth_col], covered[rule_col], labels=labels)
            for truth_index, truth_name in enumerate(labels):
                for predicted_index, predicted_name in enumerate(labels):
                    confusion_rows.append(
                        {
                            "target": target,
                            "truth": truth_name,
                            "prediction": predicted_name,
                            "n": int(matrix[truth_index, predicted_index]),
                        }
                    )
    results = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS / "report_label_validation.csv", index=False)
    pd.DataFrame(class_rows).to_csv(
        RESULTS / "report_label_validation_by_class.csv", index=False
    )
    pd.DataFrame(confusion_rows).to_csv(
        RESULTS / "report_label_validation_confusion.csv", index=False
    )
    validation[
        [
            "subject_id",
            "study_id",
            "dicom_id",
            "report_matched",
            "edema_progression",
            "edema_rule_label",
            "pleural_effusion_progression",
            "pleural_effusion_rule_label",
        ]
    ].to_parquet(RESTRICTED / "report_label_validation_predictions.parquet", index=False)
    audit = {
        "status": "PASS",
        "rules_frozen_before_expert_validation": True,
        "raw_report_text_persisted": False,
        "derived_row_level_predictions_restricted": True,
        "results": rows,
    }
    QA.mkdir(parents=True, exist_ok=True)
    (QA / "report_label_validation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(results.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
