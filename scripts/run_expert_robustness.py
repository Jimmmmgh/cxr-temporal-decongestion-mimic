"""Post hoc robustness and calibration summaries on the study-specific held-out benchmark.

The primary model was selected only with report-derived weak-label validation data.
This script never tunes the model; it summarizes frozen predictions by view subset
and compares the prespecified paired model with the current-image-only comparator.

The frozen BioViL-T encoder was pretrained on MIMIC-CXR and may therefore have
seen benchmark images without the study-specific expert labels. Accordingly,
this evaluation is not an external or pretraining-independent validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
RESULTS = ROOT / "results"
QA = ROOT / "qa"
CLASSES = ["improving", "stable", "worsening"]
CLASS_TO_INT = {name: index for index, name in enumerate(CLASSES)}
SEED = 20260722
REPLICATES = 2000


def probability_columns(tag: str, mode: str) -> list[str]:
    return [f"prob_{tag}_{mode}_{class_name}" for class_name in CLASSES]


def metric_values(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = probability / probability.sum(axis=1, keepdims=True)
    onehot = np.eye(3)[y]
    prediction = probability.argmax(axis=1)
    return {
        "macro_auroc": float(roc_auc_score(y, probability, multi_class="ovr", average="macro")),
        "macro_average_precision": float(
            average_precision_score(onehot, probability, average="macro")
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "multiclass_brier": float(np.mean(np.sum((probability - onehot) ** 2, axis=1))),
        "log_loss": float(log_loss(y, probability, labels=[0, 1, 2])),
        "top_label_ece": float(top_label_ece(y, probability)),
    }


def top_label_ece(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    confidence = probability.max(axis=1)
    correct = (probability.argmax(axis=1) == y).astype(float)
    # Equal-frequency bins avoid empty-bin instability on this modest benchmark.
    assignments = pd.qcut(
        pd.Series(confidence), q=min(bins, len(np.unique(confidence))), labels=False, duplicates="drop"
    ).to_numpy()
    value = 0.0
    for bin_index in np.unique(assignments):
        mask = assignments == bin_index
        value += float(mask.mean()) * abs(float(confidence[mask].mean() - correct[mask].mean()))
    return value


def clustered_bootstrap(
    frame: pd.DataFrame,
    y: np.ndarray,
    paired: np.ndarray,
    current: np.ndarray,
) -> dict[tuple[str, str], tuple[float, float]]:
    subjects = frame["subject_id"].astype(int).to_numpy()
    groups = {subject: np.flatnonzero(subjects == subject) for subject in np.unique(subjects)}
    subject_ids = np.asarray(list(groups), dtype=int)
    rng = np.random.default_rng(SEED)
    samples: dict[tuple[str, str], list[float]] = {}
    for _ in range(REPLICATES):
        sampled = rng.choice(subject_ids, size=len(subject_ids), replace=True)
        index = np.concatenate([groups[int(subject)] for subject in sampled])
        if len(np.unique(y[index])) < 3:
            continue
        paired_metrics = metric_values(y[index], paired[index])
        current_metrics = metric_values(y[index], current[index])
        for metric, value in paired_metrics.items():
            if metric == "top_label_ece":
                continue
            samples.setdefault(("paired", metric), []).append(value)
        for metric, value in current_metrics.items():
            if metric == "top_label_ece":
                continue
            samples.setdefault(("current_only", metric), []).append(value)
        samples.setdefault(("paired_minus_current", "macro_auroc"), []).append(
            paired_metrics["macro_auroc"] - current_metrics["macro_auroc"]
        )
    return {
        key: tuple(np.quantile(np.asarray(values), [0.025, 0.975]).astype(float))
        for key, values in samples.items()
    }


def calibration_rows(
    frame: pd.DataFrame,
    target: str,
    tag: str,
    mode: str,
    y: np.ndarray,
    probability: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for class_index, class_name in enumerate(CLASSES):
        observed = (y == class_index).astype(float)
        values = probability[:, class_index]
        assignments = pd.qcut(
            pd.Series(values), q=min(5, len(np.unique(values))), labels=False, duplicates="drop"
        ).to_numpy()
        for bin_index in np.unique(assignments):
            mask = assignments == bin_index
            rows.append(
                {
                    "target": target,
                    "model_tag": tag,
                    "mode": mode,
                    "class": class_name,
                    "bin": int(bin_index) + 1,
                    "n": int(mask.sum()),
                    "mean_probability": float(values[mask].mean()),
                    "observed_frequency": float(observed[mask].mean()),
                }
            )
    return rows


def evaluate_file(filename: str, tag: str, sensitivity: str) -> tuple[list[dict], list[dict], list[dict]]:
    predictions = pd.read_parquet(RESTRICTED / filename)
    metric_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    calibration: list[dict[str, object]] = []
    for target, truth_column in [
        ("edema", "edema_progression"),
        ("pleural_effusion", "pleural_effusion_progression"),
    ]:
        target_frame = predictions.loc[predictions["target"].eq(target)].copy()
        subsets = {
            "all_expert": target_frame,
            "same_view": target_frame.loc[target_frame["same_view"].eq(True)],
            "changed_view": target_frame.loc[target_frame["same_view"].eq(False)],
        }
        for subset_name, frame in subsets.items():
            frame = frame.loc[frame[truth_column].notna()].reset_index(drop=True)
            if len(frame) < 20:
                continue
            y = frame[truth_column].map(CLASS_TO_INT).to_numpy(dtype=int)
            if len(np.unique(y)) < 3:
                continue
            paired = frame[probability_columns(tag, "paired")].to_numpy(dtype=float)
            current = frame[probability_columns(tag, "current_only")].to_numpy(dtype=float)
            cis = clustered_bootstrap(frame, y, paired, current)
            for mode, probability in [("paired", paired), ("current_only", current)]:
                metrics = metric_values(y, probability)
                for metric, value in metrics.items():
                    low, high = cis.get((mode, metric), (np.nan, np.nan))
                    metric_rows.append(
                        {
                            "sensitivity": sensitivity,
                            "target": target,
                            "subset": subset_name,
                            "model": mode,
                            "metric": metric,
                            "value": value,
                            "ci_low": low,
                            "ci_high": high,
                            "n": int(len(frame)),
                            "subjects": int(frame["subject_id"].nunique()),
                        }
                    )
            paired_auc = metric_values(y, paired)["macro_auroc"]
            current_auc = metric_values(y, current)["macro_auroc"]
            low, high = cis[("paired_minus_current", "macro_auroc")]
            metric_rows.append(
                {
                    "sensitivity": sensitivity,
                    "target": target,
                    "subset": subset_name,
                    "model": "paired_minus_current",
                    "metric": "macro_auroc_difference",
                    "value": paired_auc - current_auc,
                    "ci_low": low,
                    "ci_high": high,
                    "n": int(len(frame)),
                    "subjects": int(frame["subject_id"].nunique()),
                }
            )
            if sensitivity == "primary" and subset_name == "all_expert":
                matrix = confusion_matrix(y, paired.argmax(axis=1), labels=[0, 1, 2])
                for truth_index, truth_name in enumerate(CLASSES):
                    for predicted_index, predicted_name in enumerate(CLASSES):
                        confusion_rows.append(
                            {
                                "target": target,
                                "truth": truth_name,
                                "prediction": predicted_name,
                                "n": int(matrix[truth_index, predicted_index]),
                            }
                        )
                calibration.extend(calibration_rows(frame, target, tag, "paired", y, paired))
                calibration.extend(
                    calibration_rows(frame, target, tag, "current_only", y, current)
                )
    return metric_rows, confusion_rows, calibration


def main() -> None:
    specifications = [
        (
            "expert_predictions_biovilt_report_clinicalholdout.parquet",
            "biovilt_report_clinicalholdout",
            "primary",
        ),
        (
            "expert_predictions_biovilt_report_clinicalholdout_stabledevice.parquet",
            "biovilt_report_clinicalholdout_stabledevice",
            "stable_device_training",
        ),
    ]
    metric_rows: list[dict] = []
    confusion_rows: list[dict] = []
    calibration_rows_all: list[dict] = []
    for filename, tag, sensitivity in specifications:
        metrics, confusion, calibration = evaluate_file(filename, tag, sensitivity)
        metric_rows.extend(metrics)
        confusion_rows.extend(confusion)
        calibration_rows_all.extend(calibration)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS / "expert_robustness.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(RESULTS / "expert_confusion_matrix.csv", index=False)
    pd.DataFrame(calibration_rows_all).to_csv(RESULTS / "expert_calibration_bins.csv", index=False)
    primary = metrics.loc[
        metrics["sensitivity"].eq("primary")
        & metrics["subset"].eq("all_expert")
        & metrics["model"].eq("paired")
        & metrics["metric"].eq("macro_auroc")
    ]
    audit = {
        "status": "PASS",
        "bootstrap_replicates": REPLICATES,
        "cluster_unit": "subject_id",
        "expert_labels_used_for_tuning": False,
        "study_specific_heldout_benchmark": True,
        "pretraining_independent_evaluation": False,
        "pretraining_independence_note": (
            "BioViL-T was pretrained on MIMIC-CXR; only study-specific head fitting, "
            "calibration, and selection excluded benchmark labels and subjects."
        ),
        "primary_macro_auroc": {
            row.target: {
                "value": float(row.value),
                "ci": [float(row.ci_low), float(row.ci_high)],
                "n": int(row.n),
            }
            for row in primary.itertuples()
        },
    }
    (QA / "expert_robustness_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
