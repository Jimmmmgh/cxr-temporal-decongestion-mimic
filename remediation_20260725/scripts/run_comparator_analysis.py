"""Run fair temporal-information comparators with repeated random seeds.

All image representations are frozen. For every target and representation, the
same shallow classification head, development/validation split, class weighting,
early-stopping rule, and five seeds are used. Expert labels are used only once
for final evaluation and subject-clustered bootstrap confidence intervals.
"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    balanced_accuracy_score,
    log_loss,
    roc_auc_score,
)
from statsmodels.stats.multitest import multipletests
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
COMPARATOR_RESTRICTED = REMEDIATION / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
RESULTS.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)

MIMIC_CXR_ROOT = Path(
    os.environ.get(
        "MIMIC_CXR_ROOT",
        PROJECT.parents[1] / "MIMIC-CXR-JPG-2.1.0",
    )
)
METADATA_CSV = MIMIC_CXR_ROOT / "mimic-cxr-2.0.0-metadata.csv.gz"
SEEDS = list(range(20260721, 20260726))
BOOTSTRAP_REPLICATES = 2000
CLASSES = ["improving", "stable", "worsening"]
CLASS_TO_INT = {value: index for index, value in enumerate(CLASSES)}
MODES = [
    "paired_original",
    "current_only",
    "prior_only",
    "reversed",
    "shuffled_prior",
    "metadata",
]


class ChangeNet(nn.Module):
    def __init__(self, dimensions: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimensions, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / float(temperature)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def logits_for(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            batch = torch.from_numpy(x[start : start + 2048]).cuda(
                non_blocking=True
            )
            values.append(model(batch).cpu().numpy())
    return np.concatenate(values)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    optimized = minimize_scalar(
        lambda log_temperature: log_loss(
            y,
            softmax(logits, float(np.exp(log_temperature))),
            labels=[0, 1, 2],
        ),
        bounds=(-3.0, 3.0),
        method="bounded",
    )
    return float(np.exp(optimized.x))


def fit_head(
    x_development: np.ndarray,
    y_development: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    seed: int,
) -> tuple[nn.Module, dict[str, object]]:
    set_seed(seed)
    counts = np.bincount(y_development, minlength=3).astype(float)
    weights = torch.tensor(
        counts.sum() / (3 * counts), dtype=torch.float32, device="cuda"
    )
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_development),
            torch.from_numpy(y_development),
        ),
        batch_size=1024,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=True,
    )
    model = ChangeNet(x_development.shape[1]).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_loss = math.inf
    best_epoch = 0
    best_state = None
    patience = 0
    for epoch in range(1, 41):
        model.train()
        for x_batch, y_batch in loader:
            x_batch = x_batch.cuda(non_blocking=True)
            y_batch = y_batch.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
        validation_logits = logits_for(model, x_validation)
        validation_loss = float(
            log_loss(
                y_validation,
                softmax(validation_logits),
                labels=[0, 1, 2],
            )
        )
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if patience >= 7:
            break
    if best_state is None:
        raise RuntimeError("No valid model state")
    model.load_state_dict(best_state)
    validation_logits = logits_for(model, x_validation)
    temperature = fit_temperature(validation_logits, y_validation)
    return model, {
        "best_epoch": best_epoch,
        "validation_log_loss": best_loss,
        "temperature": temperature,
    }


def standardize(
    development: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = development.mean(axis=0).astype(np.float32)
    scale = development.std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return tuple(
        ((value - mean) / scale).astype(np.float32)
        for value in [development, validation, test]
    )


def pair_keys(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["previous_dicom_id"].astype(str)
        + "__"
        + frame["dicom_id"].astype(str)
    )


def lookup_matrix(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    lookup: dict[str, int],
) -> np.ndarray:
    keys = pair_keys(frame)
    missing = [key for key in keys if key not in lookup]
    if missing:
        raise KeyError(f"Missing {len(missing)} representations: {missing[:3]}")
    return matrix[[lookup[key] for key in keys]].astype(np.float32, copy=False)


def study_datetime(metadata: pd.DataFrame) -> pd.Series:
    dates = (
        pd.to_numeric(metadata["StudyDate"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .str.zfill(8)
    )
    times = (
        np.floor(pd.to_numeric(metadata["StudyTime"], errors="coerce").fillna(0))
        .astype("int64")
        .astype("string")
        .str.zfill(6)
        .str[:6]
    )
    return pd.to_datetime(
        dates + times, format="%Y%m%d%H%M%S", errors="coerce"
    )


def attach_expert_interval(expert: pd.DataFrame) -> pd.DataFrame:
    metadata = pd.read_csv(
        METADATA_CSV,
        usecols=[
            "dicom_id",
            "StudyDate",
            "StudyTime",
            "ViewPosition",
        ],
        low_memory=False,
    )
    metadata["image_datetime"] = study_datetime(metadata)
    metadata = metadata.drop_duplicates("dicom_id", keep="first")
    current = metadata.rename(
        columns={
            "image_datetime": "current_datetime",
            "ViewPosition": "metadata_current_view",
        }
    )[["dicom_id", "current_datetime", "metadata_current_view"]]
    previous = metadata.rename(
        columns={
            "dicom_id": "previous_dicom_id",
            "image_datetime": "previous_datetime",
            "ViewPosition": "metadata_previous_view",
        }
    )[
        [
            "previous_dicom_id",
            "previous_datetime",
            "metadata_previous_view",
        ]
    ]
    output = expert.merge(current, on="dicom_id", how="left", validate="many_to_one")
    output = output.merge(
        previous, on="previous_dicom_id", how="left", validate="many_to_one"
    )
    output["interval_hours"] = (
        output["current_datetime"] - output["previous_datetime"]
    ).dt.total_seconds() / 3600
    output["current_view_for_metadata"] = output["current_view"].fillna(
        output["metadata_current_view"]
    )
    output["previous_view_for_metadata"] = output["previous_view"].fillna(
        output["metadata_previous_view"]
    )
    return output


def metadata_feature_frames(
    development: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def raw(frame: pd.DataFrame, expert: bool) -> pd.DataFrame:
        if expert:
            current_view = frame["current_view_for_metadata"]
            previous_view = frame["previous_view_for_metadata"]
        else:
            current_view = frame["ViewPosition"]
            previous_view = frame["previous_ViewPosition"]
        interval = pd.to_numeric(frame["interval_hours"], errors="coerce")
        current = current_view.astype("string").fillna("Unknown")
        previous = previous_view.astype("string").fillna("Unknown")
        return pd.DataFrame(
            {
                "log1p_interval_hours": np.log1p(interval.clip(lower=0)),
                "interval_missing": interval.isna().astype(float),
                "same_view": current.eq(previous).astype(float),
                "current_view": current,
                "previous_view": previous,
                "view_pair": previous + "_to_" + current,
            },
            index=frame.index,
        )

    development_raw = raw(development, expert=False)
    validation_raw = raw(validation, expert=False)
    test_raw = raw(test, expert=True)
    categorical = ["current_view", "previous_view", "view_pair"]
    development_encoded = pd.get_dummies(
        development_raw,
        columns=categorical,
        dtype=float,
    )
    validation_encoded = pd.get_dummies(
        validation_raw,
        columns=categorical,
        dtype=float,
    ).reindex(columns=development_encoded.columns, fill_value=0)
    test_encoded = pd.get_dummies(
        test_raw,
        columns=categorical,
        dtype=float,
    ).reindex(columns=development_encoded.columns, fill_value=0)
    median = development_encoded["log1p_interval_hours"].median()
    for value in [development_encoded, validation_encoded, test_encoded]:
        value["log1p_interval_hours"] = value[
            "log1p_interval_hours"
        ].fillna(median)
    return tuple(
        value.to_numpy(dtype=np.float32)
        for value in [development_encoded, validation_encoded, test_encoded]
    )


def macro_auc(y: np.ndarray, probability: np.ndarray) -> float:
    return float(
        roc_auc_score(y, probability, multi_class="ovr", average="macro")
    )


def metric_values(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    onehot = np.eye(3)[y]
    return {
        "macro_auroc": macro_auc(y, probability),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, probability.argmax(axis=1))
        ),
        "log_loss": float(log_loss(y, probability, labels=[0, 1, 2])),
        "multiclass_brier": float(
            np.mean(np.sum((probability - onehot) ** 2, axis=1))
        ),
    }


def clustered_bootstrap_metrics(
    frame: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    seed: int,
) -> dict[str, tuple[float, float]]:
    subject = frame["subject_id"].astype(int).to_numpy()
    groups = {
        value: np.flatnonzero(subject == value)
        for value in np.unique(subject)
    }
    subjects = np.asarray(list(groups))
    rng = np.random.default_rng(seed)
    values = {"macro_auroc": [], "balanced_accuracy": []}
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(subjects, len(subjects), replace=True)
        index = np.concatenate([groups[int(value)] for value in sampled])
        if len(np.unique(y[index])) < 3:
            continue
        values["macro_auroc"].append(macro_auc(y[index], probability[index]))
        values["balanced_accuracy"].append(
            balanced_accuracy_score(
                y[index], probability[index].argmax(axis=1)
            )
        )
    return {
        metric: tuple(np.quantile(np.asarray(metric_values), [0.025, 0.975]))
        for metric, metric_values in values.items()
    }


def pairwise_bootstrap(
    frame: pd.DataFrame,
    y: np.ndarray,
    reference: np.ndarray,
    comparator: np.ndarray,
    seed: int,
) -> dict[str, float]:
    subject = frame["subject_id"].astype(int).to_numpy()
    groups = {
        value: np.flatnonzero(subject == value)
        for value in np.unique(subject)
    }
    subjects = np.asarray(list(groups))
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(subjects, len(subjects), replace=True)
        index = np.concatenate([groups[int(value)] for value in sampled])
        if len(np.unique(y[index])) < 3:
            continue
        differences.append(
            macro_auc(y[index], reference[index])
            - macro_auc(y[index], comparator[index])
        )
    values = np.asarray(differences)
    p_value = min(
        1.0,
        2
        * min(
            (np.count_nonzero(values <= 0) + 1) / (len(values) + 1),
            (np.count_nonzero(values >= 0) + 1) / (len(values) + 1),
        ),
    )
    return {
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "p_value": float(p_value),
        "valid_replicates": int(len(values)),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for repeated comparator heads")
    original = np.load(RESTRICTED / "biovilt_pair_embeddings.npz")
    original_matrix = original["embedding"].astype(np.float32)
    original_lookup = {
        str(value): index for index, value in enumerate(original["pair_key"])
    }
    comparator = np.load(
        COMPARATOR_RESTRICTED / "temporal_comparator_embeddings.npz"
    )
    comparator_lookup = {
        str(value): index for index, value in enumerate(comparator["pair_key"])
    }
    comparator_matrices = {
        mode: comparator[mode].astype(np.float32)
        for mode in ["prior_only", "reversed", "shuffled_prior"]
    }

    weak = pd.read_parquet(RESTRICTED / "weak_pairs_report_labeled.parquet")
    clinical = pd.read_parquet(
        RESTRICTED / "clinical_pairs_all.parquet", columns=["subject_id"]
    )
    clinical_subjects = set(clinical["subject_id"].astype(int))
    weak = weak.loc[
        ~weak["subject_id"].astype(int).isin(clinical_subjects)
    ].copy()
    expert = attach_expert_interval(
        pd.read_parquet(RESTRICTED / "expert_pairs.parquet")
    )

    seed_rows: list[dict[str, object]] = []
    ensemble_rows: list[dict[str, object]] = []
    pairwise_rows: list[dict[str, object]] = []
    ensemble_probabilities: dict[tuple[str, str], np.ndarray] = {}
    target_test_frames: dict[str, pd.DataFrame] = {}
    target_y: dict[str, np.ndarray] = {}

    for target_index, (target, weak_label, expert_label) in enumerate(
        [
            ("edema", "edema_report_progression", "edema_progression"),
            (
                "pleural_effusion",
                "pleural_effusion_report_progression",
                "pleural_effusion_progression",
            ),
        ]
    ):
        labelled = weak.loc[weak[weak_label].notna()].copy()
        labelled["y"] = labelled[weak_label].map(CLASS_TO_INT).astype(int)
        development = labelled.loc[
            labelled["partition"].eq("development")
        ].copy()
        validation = labelled.loc[
            labelled["partition"].eq("validation")
        ].copy()
        test = expert.loc[expert[expert_label].notna()].copy().reset_index(drop=True)
        test["y"] = test[expert_label].map(CLASS_TO_INT).astype(int)
        target_test_frames[target] = test
        target_y[target] = test["y"].to_numpy(dtype=int)

        mode_features: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for mode in MODES:
            if mode == "metadata":
                arrays = metadata_feature_frames(development, validation, test)
            elif mode == "paired_original":
                arrays = tuple(
                    lookup_matrix(frame, original_matrix, original_lookup)
                    for frame in [development, validation, test]
                )
            elif mode == "current_only":
                arrays = tuple(
                    lookup_matrix(frame, original_matrix, original_lookup)[:, :256]
                    for frame in [development, validation, test]
                )
            else:
                matrix = comparator_matrices[mode]
                arrays = tuple(
                    lookup_matrix(frame, matrix, comparator_lookup)
                    for frame in [development, validation, test]
                )
            mode_features[mode] = standardize(*arrays)

        for mode_index, mode in enumerate(MODES):
            x_development, x_validation, x_test = mode_features[mode]
            seed_probabilities: list[np.ndarray] = []
            for seed in SEEDS:
                model, fitting = fit_head(
                    x_development,
                    development["y"].to_numpy(dtype=np.int64),
                    x_validation,
                    validation["y"].to_numpy(dtype=np.int64),
                    seed,
                )
                test_logits = logits_for(model, x_test)
                probability = softmax(
                    test_logits, temperature=float(fitting["temperature"])
                )
                seed_probabilities.append(probability)
                for metric, value in metric_values(
                    target_y[target], probability
                ).items():
                    seed_rows.append(
                        {
                            "target": target,
                            "mode": mode,
                            "seed": seed,
                            "metric": metric,
                            "value": value,
                            "best_epoch": fitting["best_epoch"],
                            "validation_log_loss": fitting[
                                "validation_log_loss"
                            ],
                            "temperature": fitting["temperature"],
                            "development_n": int(len(development)),
                            "validation_n": int(len(validation)),
                            "expert_n": int(len(test)),
                            "input_dimensions": int(x_development.shape[1]),
                        }
                    )
            ensemble = np.mean(seed_probabilities, axis=0)
            ensemble_probabilities[(target, mode)] = ensemble
            ci = clustered_bootstrap_metrics(
                test,
                target_y[target],
                ensemble,
                seed=SEEDS[0] + target_index * 100 + mode_index,
            )
            for metric, value in metric_values(
                target_y[target], ensemble
            ).items():
                low = high = np.nan
                if metric in ci:
                    low, high = ci[metric]
                ensemble_rows.append(
                    {
                        "target": target,
                        "mode": mode,
                        "metric": metric,
                        "value": value,
                        "ci_low": low,
                        "ci_high": high,
                        "ci_method": (
                            "subject_clustered_bootstrap"
                            if metric in ci
                            else "not_computed"
                        ),
                        "seeds_ensembled": len(SEEDS),
                        "expert_n": int(len(test)),
                        "expert_subjects": int(test["subject_id"].nunique()),
                    }
                )

        reference = ensemble_probabilities[(target, "paired_original")]
        for mode_index, mode in enumerate(MODES[1:], start=1):
            comparator_probability = ensemble_probabilities[(target, mode)]
            bootstrap = pairwise_bootstrap(
                test,
                target_y[target],
                reference,
                comparator_probability,
                seed=SEEDS[0] + target_index * 1000 + mode_index,
            )
            pairwise_rows.append(
                {
                    "target": target,
                    "reference": "paired_original",
                    "comparator": mode,
                    "macro_auroc_difference_reference_minus_comparator": (
                        macro_auc(target_y[target], reference)
                        - macro_auc(target_y[target], comparator_probability)
                    ),
                    "ci_low": bootstrap["ci_low"],
                    "ci_high": bootstrap["ci_high"],
                    "p_value": bootstrap["p_value"],
                    "valid_bootstrap_replicates": bootstrap[
                        "valid_replicates"
                    ],
                    "bootstrap_unit": "subject",
                }
            )

    seed_frame = pd.DataFrame(seed_rows)
    seed_frame.to_csv(RESULTS / "comparator_seed_metrics.csv", index=False)
    ensemble_frame = pd.DataFrame(ensemble_rows)
    ensemble_frame.to_csv(
        RESULTS / "comparator_ensemble_metrics.csv", index=False
    )
    pairwise_frame = pd.DataFrame(pairwise_rows)
    pairwise_frame["p_holm"] = multipletests(
        pairwise_frame["p_value"], method="holm"
    )[1]
    pairwise_frame["p_fdr_bh"] = multipletests(
        pairwise_frame["p_value"], method="fdr_bh"
    )[1]
    pairwise_frame.to_csv(
        RESULTS / "comparator_pairwise_differences.csv", index=False
    )

    summary_rows: list[dict[str, object]] = []
    for (target, mode, metric), subset in seed_frame.groupby(
        ["target", "mode", "metric"]
    ):
        values = subset["value"].to_numpy(dtype=float)
        standard_error = values.std(ddof=1) / math.sqrt(len(values))
        critical = stats.t.ppf(0.975, len(values) - 1)
        summary_rows.append(
            {
                "target": target,
                "mode": mode,
                "metric": metric,
                "seeds": len(values),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "seed_mean_ci_low": float(
                    values.mean() - critical * standard_error
                ),
                "seed_mean_ci_high": float(
                    values.mean() + critical * standard_error
                ),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "interpretation": (
                    "Across-initialization stability interval; population "
                    "uncertainty is in comparator_ensemble_metrics.csv."
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        RESULTS / "comparator_seed_summary.csv", index=False
    )

    audit = {
        "status": "PASS",
        "device": torch.cuda.get_device_name(0),
        "representations": MODES,
        "seeds": SEEDS,
        "fixed_head": {
            "hidden": 128,
            "dropout": 0.20,
            "weight_decay": 1e-4,
            "maximum_epochs": 40,
            "early_stopping_patience": 7,
        },
        "temperature_scaling": "Validation-set scalar temperature per seed.",
        "expert_labels_used_for_training_or_selection": False,
        "clinical_subjects_excluded_from_weak_training": True,
        "pretraining_independent_evaluation": False,
        "pretraining_boundary": (
            "The frozen BioViL-T encoder was pretrained on MIMIC-CXR; this "
            "experiment isolates temporal information but is not independent "
            "external validation."
        ),
        "metadata_features": (
            "log interval, interval missingness, same-view indicator, current "
            "view, previous view, and view pair only."
        ),
        "shuffled_prior": (
            "Cross-subject prior within development, validation, or expert "
            "partition; fixed before head training."
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
    }
    (QA / "comparator_analysis_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    checks = {
        "five_seeds_per_target_mode_metric": bool(
            seed_frame.groupby(["target", "mode", "metric"])["seed"]
            .nunique()
            .eq(len(SEEDS))
            .all()
        ),
        "all_requested_modes_present": set(seed_frame["mode"]) == set(MODES),
        "probability_metrics_finite": bool(
            np.isfinite(seed_frame["value"]).all()
        ),
        "multiplicity_adjustments_bounded": bool(
            pairwise_frame[["p_holm", "p_fdr_bh"]]
            .ge(0)
            .all(axis=None)
            and pairwise_frame[["p_holm", "p_fdr_bh"]]
            .le(1)
            .all(axis=None)
        ),
    }
    (QA / "comparator_validation_assertions.json").write_text(
        json.dumps(
            {
                "status": "PASS" if all(checks.values()) else "FAIL",
                "checks": checks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not all(checks.values()):
        raise RuntimeError(f"Comparator assertions failed: {checks}")
    print(
        ensemble_frame.loc[
            ensemble_frame["metric"].eq("macro_auroc")
        ].to_string(index=False),
        flush=True,
    )
    print(json.dumps({"status": "PASS", **checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()
