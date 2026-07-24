"""Train weak-label temporal heads on frozen BioViL-T pair embeddings."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, balanced_accuracy_score, log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
QA = ROOT / "qa"
CLASSES = ["improving", "stable", "worsening"]
CLASS_TO_INT = {value: index for index, value in enumerate(CLASSES)}
SEED = 20260722


class ChangeNet(nn.Module):
    def __init__(self, dimensions: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimensions, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pair_keys(frame: pd.DataFrame, previous_col: str, current_col: str) -> pd.Series:
    return frame[previous_col].astype(str) + "__" + frame[current_col].astype(str)


def load_embeddings() -> tuple[np.ndarray, dict[str, int]]:
    data = np.load(RESTRICTED / "biovilt_pair_embeddings.npz")
    matrix = data["embedding"].astype(np.float32)
    lookup = {str(value): index for index, value in enumerate(data["pair_key"])}
    return matrix, lookup


def feature_array(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    lookup: dict[str, int],
    previous_col: str,
    current_col: str,
    mode: str,
) -> np.ndarray:
    keys = pair_keys(frame, previous_col, current_col)
    missing = [key for key in keys if key not in lookup]
    if missing:
        raise KeyError(f"Missing {len(missing)} pair embeddings; examples: {missing[:3]}")
    matrix = embeddings[[lookup[key] for key in keys]]
    if mode == "current_only":
        # BioViL-T decomposes its 512-D output into current-image static
        # features (first 256) and prior-conditioned difference features.
        matrix = matrix[:, :256]
    return matrix.astype(np.float32, copy=False)


def standardize(
    development: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    mean = development.mean(axis=0).astype(np.float32)
    scale = development.std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return tuple([((development - mean) / scale).astype(np.float32)] + [
        ((array - mean) / scale).astype(np.float32) for array in others
    ] + [mean, scale])


def logits_for(model: nn.Module, x: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).cuda(non_blocking=True)
            output.append(model(batch).cpu().numpy())
    return np.concatenate(output)


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / float(temperature)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def probabilities(
    model: nn.Module,
    x: np.ndarray,
    batch_size: int = 2048,
    temperature: float = 1.0,
) -> np.ndarray:
    return softmax_numpy(logits_for(model, x, batch_size=batch_size), temperature=temperature)


def fit_temperature(model: nn.Module, x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    logits = logits_for(model, x)
    before = float(log_loss(y, softmax_numpy(logits), labels=[0, 1, 2]))
    optimized = minimize_scalar(
        lambda log_temperature: log_loss(
            y,
            softmax_numpy(logits, temperature=float(np.exp(log_temperature))),
            labels=[0, 1, 2],
        ),
        bounds=(-3.0, 3.0),
        method="bounded",
    )
    temperature = float(np.exp(optimized.x))
    after = float(log_loss(y, softmax_numpy(logits, temperature=temperature), labels=[0, 1, 2]))
    return temperature, before, after


def fit_model(
    x_development: np.ndarray,
    y_development: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    model_name: str,
) -> tuple[nn.Module, dict[str, object]]:
    counts = np.bincount(y_development, minlength=3).astype(float)
    class_weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device="cuda")
    candidates = [
        {"hidden": 64, "dropout": 0.10, "weight_decay": 1e-4},
        {"hidden": 128, "dropout": 0.20, "weight_decay": 1e-4},
        {"hidden": 256, "dropout": 0.30, "weight_decay": 1e-3},
    ]
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_development), torch.from_numpy(y_development)),
        batch_size=1024,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    records: list[dict[str, object]] = []
    winner: dict[str, object] | None = None
    for candidate_index, candidate in enumerate(candidates):
        set_seed(SEED + candidate_index)
        model = ChangeNet(x_development.shape[1], candidate["hidden"], candidate["dropout"]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=candidate["weight_decay"])
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        best_loss = math.inf
        best_epoch = 0
        best_state = None
        patience = 0
        for epoch in range(1, 61):
            model.train()
            for x_batch, y_batch in loader:
                x_batch = x_batch.cuda(non_blocking=True)
                y_batch = y_batch.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x_batch), y_batch)
                loss.backward()
                optimizer.step()
            validation_probability = probabilities(model, x_validation)
            validation_loss = log_loss(y_validation, validation_probability, labels=[0, 1, 2])
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience = 0
            else:
                patience += 1
            if patience >= 8:
                break
        record = {**candidate, "validation_log_loss": float(best_loss), "best_epoch": int(best_epoch)}
        records.append(record)
        if winner is None or best_loss < winner["validation_log_loss"]:
            winner = {**record, "state_dict": best_state, "input_dimensions": x_development.shape[1]}
    assert winner is not None
    model = ChangeNet(int(winner["input_dimensions"]), int(winner["hidden"]), float(winner["dropout"])).cuda()
    model.load_state_dict(winner.pop("state_dict"))
    return model, {
        "model_name": model_name,
        "selected": winner,
        "search": records,
        "class_counts": {CLASSES[index]: int(counts[index]) for index in range(3)},
    }


def metric_set(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    onehot = np.eye(3)[y]
    return {
        "macro_auroc": float(roc_auc_score(y, probability, multi_class="ovr", average="macro")),
        "macro_average_precision": float(average_precision_score(onehot, probability, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y, probability.argmax(axis=1))),
        "log_loss": float(log_loss(y, probability, labels=[0, 1, 2])),
        "multiclass_brier": float(np.mean(np.sum((probability - onehot) ** 2, axis=1))),
    }


def clustered_bootstrap(
    frame: pd.DataFrame,
    y: np.ndarray,
    paired_probability: np.ndarray,
    current_probability: np.ndarray,
    replicates: int = 2000,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(SEED)
    subject_values = frame["subject_id"].to_numpy(dtype=int)
    groups = {subject: np.flatnonzero(subject_values == subject) for subject in np.unique(subject_values)}
    subjects = np.asarray(list(groups))
    values = {"paired": [], "current": [], "difference": []}
    for _ in range(replicates):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        index = np.concatenate([groups[int(subject)] for subject in sampled])
        if len(np.unique(y[index])) < 3:
            continue
        paired = roc_auc_score(y[index], paired_probability[index], multi_class="ovr", average="macro")
        current = roc_auc_score(y[index], current_probability[index], multi_class="ovr", average="macro")
        values["paired"].append(paired)
        values["current"].append(current)
        values["difference"].append(paired - current)
    return {
        key: tuple(np.quantile(np.asarray(value), [0.025, 0.975]).astype(float))
        for key, value in values.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-source", choices=["chexpert", "report"], default="chexpert")
    parser.add_argument("--stable-device-training", action="store_true")
    parser.add_argument(
        "--exclude-clinical-subjects",
        action="store_true",
        help="Exclude every subject in the clinical-validity cohort from weak-label model development.",
    )
    args = parser.parse_args()
    set_seed(SEED)
    if args.label_source == "report":
        weak = pd.read_parquet(RESTRICTED / "weak_pairs_report_labeled.parquet")
        target_columns = [
            ("edema", "edema_report_progression", "edema_progression"),
            (
                "pleural_effusion",
                "pleural_effusion_report_progression",
                "pleural_effusion_progression",
            ),
        ]
        tag = "biovilt_report"
    else:
        weak = pd.read_parquet(RESTRICTED / "weak_pairs.parquet")
        target_columns = [
            ("edema", "edema_class", "edema_progression"),
            ("pleural_effusion", "effusion_class", "pleural_effusion_progression"),
        ]
        tag = "biovilt"
    expert = pd.read_parquet(RESTRICTED / "expert_pairs.parquet")
    clinical = pd.read_parquet(RESTRICTED / "clinical_pairs_all.parquet")
    weak_rows_before_clinical_exclusion = int(len(weak))
    clinical_subjects = set(clinical["subject_id"].astype(int))
    if args.exclude_clinical_subjects:
        weak = weak.loc[~weak["subject_id"].astype(int).isin(clinical_subjects)].copy()
        tag += "_clinicalholdout"
    if args.stable_device_training:
        tag += "_stabledevice"
    embeddings, lookup = load_embeddings()
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    clinical_scores: dict[tuple[str, str], np.ndarray] = {}
    audit: dict[str, object] = {
        "status": "PASS",
        "encoder": "microsoft/BiomedVLP-BioViL-T v1.0 (frozen)",
        "encoder_pretraining_domain": "MIMIC-CXR",
        "pretraining_independent_evaluation": False,
        "pretraining_independence_note": (
            "The released BioViL-T encoder was pretrained on MIMIC-CXR and may have "
            "seen expert or clinical images without study-specific labels. Subject "
            "exclusion applies to downstream head fitting and selection only."
        ),
        "label_source": args.label_source,
        "stable_device_training": bool(args.stable_device_training),
        "clinical_subjects_excluded_from_training": bool(args.exclude_clinical_subjects),
        "weak_rows_before_clinical_exclusion": weak_rows_before_clinical_exclusion,
        "weak_rows_after_clinical_exclusion": int(len(weak)),
        "expert_labels_used_for_training_or_selection": False,
        "targets": {},
    }

    for target, weak_label, expert_label in target_columns:
        labelled = weak.loc[weak[weak_label].notna()].copy()
        if args.stable_device_training:
            labelled = labelled.loc[labelled["same_support_device_label"].eq(True)].copy()
        labelled["y"] = labelled[weak_label].map(CLASS_TO_INT).astype(int)
        development = labelled.loc[labelled["partition"].eq("development")].copy()
        validation = labelled.loc[labelled["partition"].eq("validation")].copy()
        test = expert.loc[expert[expert_label].notna()].copy().reset_index(drop=True)
        test["y"] = test[expert_label].map(CLASS_TO_INT).astype(int)

        target_probabilities: dict[str, np.ndarray] = {}
        target_metadata: dict[str, object] = {}
        for mode in ["paired", "current_only"]:
            x_development = feature_array(
                development, embeddings, lookup, "previous_dicom_id", "dicom_id", mode
            )
            x_validation = feature_array(
                validation, embeddings, lookup, "previous_dicom_id", "dicom_id", mode
            )
            x_test = feature_array(test, embeddings, lookup, "previous_dicom_id", "dicom_id", mode)
            x_clinical = feature_array(
                clinical, embeddings, lookup, "dicom_id", "followup_dicom_id", mode
            )
            x_development, x_validation, x_test, x_clinical, mean, scale = standardize(
                x_development, x_validation, x_test, x_clinical
            )
            model, metadata = fit_model(
                x_development,
                development["y"].to_numpy(dtype=np.int64),
                x_validation,
                validation["y"].to_numpy(dtype=np.int64),
                f"{target}_{tag}_{mode}",
            )
            temperature, calibration_loss_before, calibration_loss_after = fit_temperature(
                model,
                x_validation,
                validation["y"].to_numpy(dtype=np.int64),
            )
            metadata.update(
                {
                    "mean": mean,
                    "scale": scale,
                    "classes": CLASSES,
                    "temperature": temperature,
                    "validation_log_loss_before_temperature_scaling": calibration_loss_before,
                    "validation_log_loss_after_temperature_scaling": calibration_loss_after,
                }
            )
            torch.save(model.state_dict(), MODELS / f"{target}_{tag}_{mode}.pt")
            joblib.dump(metadata, MODELS / f"{target}_{tag}_{mode}_metadata.joblib")
            target_probabilities[mode] = probabilities(model, x_test, temperature=temperature)
            clinical_scores[(target, mode)] = probabilities(
                model, x_clinical, temperature=temperature
            )
            target_metadata[mode] = {
                **metadata["selected"],
                "temperature": temperature,
                "validation_log_loss_before_temperature_scaling": calibration_loss_before,
                "validation_log_loss_after_temperature_scaling": calibration_loss_after,
            }

        y_test = test["y"].to_numpy(dtype=int)
        ci = clustered_bootstrap(
            test, y_test, target_probabilities["paired"], target_probabilities["current_only"]
        )
        for mode, probability in target_probabilities.items():
            metrics = metric_set(y_test, probability)
            for metric, value in metrics.items():
                low = high = np.nan
                if metric == "macro_auroc":
                    low, high = ci["paired" if mode == "paired" else "current"]
                rows.append(
                    {
                        "target": target,
                        "subset": "all_expert",
                        "model": f"{tag}_{mode}",
                        "metric": metric,
                        "value": value,
                        "ci_low": low,
                        "ci_high": high,
                        "n": len(test),
                    }
                )
            for class_index, class_name in enumerate(CLASSES):
                rows.append(
                    {
                        "target": target,
                        "subset": "all_expert",
                        "model": f"{tag}_{mode}",
                        "metric": f"auroc_{class_name}",
                        "value": roc_auc_score(y_test == class_index, probability[:, class_index]),
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                        "n": len(test),
                    }
                )
        paired_auc = metric_set(y_test, target_probabilities["paired"])["macro_auroc"]
        current_auc = metric_set(y_test, target_probabilities["current_only"])["macro_auroc"]
        rows.append(
            {
                "target": target,
                "subset": "all_expert",
                "model": f"{tag}_paired_minus_current",
                "metric": "macro_auroc_difference",
                "value": paired_auc - current_auc,
                "ci_low": ci["difference"][0],
                "ci_high": ci["difference"][1],
                "n": len(test),
            }
        )
        prediction = test[["subject_id", "study_id", "dicom_id", expert_label, "same_view"]].copy()
        prediction["target"] = target
        for mode, probability in target_probabilities.items():
            for class_index, class_name in enumerate(CLASSES):
                prediction[f"prob_{tag}_{mode}_{class_name}"] = probability[:, class_index]
        predictions.append(prediction)
        audit["targets"][target] = {
            "weak_rows": int(len(labelled)),
            "development_rows": int(len(development)),
            "validation_rows": int(len(validation)),
            "expert_rows": int(len(test)),
            "expert_subject_overlap": int(len(set(labelled["subject_id"]) & set(test["subject_id"]))),
            "clinical_subject_overlap": int(
                len(set(labelled["subject_id"].astype(int)) & clinical_subjects)
            ),
            "models": target_metadata,
            "paired_expert_macro_auroc": paired_auc,
            "current_expert_macro_auroc": current_auc,
        }

    performance = pd.DataFrame(rows)
    performance.to_csv(RESULTS / f"expert_model_performance_{tag}.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(
        RESTRICTED / f"expert_predictions_{tag}.parquet", index=False
    )
    for (target, mode), probability in clinical_scores.items():
        for class_index, class_name in enumerate(CLASSES):
            clinical[f"{target}_{tag}_{mode}_prob_{class_name}"] = probability[:, class_index]
        clinical[f"{target}_{tag}_{mode}_decongestion_score"] = (
            probability[:, 0] - probability[:, 2]
        )
        # Preserve the original paired-score column names for downstream compatibility.
        if mode == "paired":
            for class_index, class_name in enumerate(CLASSES):
                clinical[f"{target}_{tag}_prob_{class_name}"] = probability[:, class_index]
            clinical[f"{target}_{tag}_decongestion_score"] = probability[:, 0] - probability[:, 2]
    edema_present = clinical["edema"].eq(1)
    effusion_present = clinical["pleural_effusion"].eq(1)
    denominator = edema_present.astype(int) + effusion_present.astype(int)
    for mode in ["paired", "current_only"]:
        numerator = (
            clinical[f"edema_{tag}_{mode}_decongestion_score"].where(edema_present, 0)
            + clinical[f"pleural_effusion_{tag}_{mode}_decongestion_score"].where(
                effusion_present, 0
            )
        )
        clinical[f"{tag}_{mode}_fluid_decongestion_score"] = numerator / denominator
    clinical[f"{tag}_fluid_decongestion_score"] = clinical[
        f"{tag}_paired_fluid_decongestion_score"
    ]
    clinical.to_parquet(RESTRICTED / f"clinical_pairs_scored_{tag}.parquet", index=False)
    (QA / f"{tag}_model_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(performance.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
