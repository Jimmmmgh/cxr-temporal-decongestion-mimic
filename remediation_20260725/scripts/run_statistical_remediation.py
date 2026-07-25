"""Independent statistical remediation for the decongestion-response study.

The script reads existing restricted row-level data and writes only aggregate
results and QA evidence under ``remediation_20260725``. It does not modify any
manuscript, submission, figure, table, or existing project result.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from statsmodels.stats.multitest import multipletests


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
RESULTS.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)

SEED = 20260725
BOOTSTRAP_REPLICATES = 2000
MI_REPLICATES = 20
SCALE = 0.5
OUTCOME = "interval_net_balance_ml_kg_h"
PAIRED_SCORE = "biovilt_report_clinicalholdout_fluid_decongestion_score"
CURRENT_SCORE = "biovilt_report_clinicalholdout_current_only_fluid_decongestion_score"
EDEMA_SCORE = (
    "edema_biovilt_report_clinicalholdout_paired_decongestion_score"
)
EFFUSION_SCORE = (
    "pleural_effusion_biovilt_report_clinicalholdout_paired_decongestion_score"
)
NUMERIC_ADJUSTERS = [
    "age",
    "edema",
    "pleural_effusion",
    "baseline_creatinine",
    "baseline_bun",
    "mbp_mean_6h",
    "baseline_support_level",
    "support_devices",
    "followup_support_devices",
    "weight_kg",
    "loop_equivalent_between_cxrs",
    "interval_hours",
]
CATEGORICAL_ADJUSTERS = ["gender", "first_careunit", "view_position"]
CLASSES = ["improving", "stable", "worsening"]
CLASS_TO_INT = {name: index for index, name in enumerate(CLASSES)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def rank_reduce(design: pd.DataFrame, protected: Iterable[str]) -> pd.DataFrame:
    protected = [column for column in protected if column in design.columns]
    ordered = protected + [
        column for column in design.columns if column not in set(protected)
    ]
    keep: list[str] = []
    rank = 0
    for column in ordered:
        candidate = keep + [column]
        candidate_rank = np.linalg.matrix_rank(
            design[candidate].to_numpy(dtype=float)
        )
        if candidate_rank > rank:
            keep.append(column)
            rank = candidate_rank
    return design[keep]


def design_matrix(
    frame: pd.DataFrame,
    score_columns: list[str],
    missing_strategy: str,
) -> pd.DataFrame:
    x = frame[NUMERIC_ADJUSTERS + CATEGORICAL_ADJUSTERS].copy()
    for column in NUMERIC_ADJUSTERS:
        if missing_strategy == "indicator":
            x[f"{column}_missing"] = x[column].isna().astype(float)
            median = x[column].median()
            x[column] = x[column].fillna(0.0 if pd.isna(median) else median)
        elif missing_strategy == "complete":
            if x[column].isna().any():
                raise ValueError(f"Complete design still has missing {column}")
        else:
            raise ValueError(missing_strategy)
    x["loop_equivalent_between_cxrs"] = np.log1p(
        x["loop_equivalent_between_cxrs"].clip(lower=0)
    )
    for column in CATEGORICAL_ADJUSTERS:
        if missing_strategy == "indicator":
            x[column] = x[column].astype("string").fillna("Unknown")
        else:
            if x[column].isna().any():
                raise ValueError(f"Complete design still has missing {column}")
            x[column] = x[column].astype("string")
    x = pd.get_dummies(
        x, columns=CATEGORICAL_ADJUSTERS, drop_first=True, dtype=float
    )
    for index, score in reversed(list(enumerate(score_columns))):
        x.insert(index, score, frame[score].to_numpy(dtype=float))
    x = sm.add_constant(x.astype(float), has_constant="add")
    return rank_reduce(x, ["const", *score_columns])


def fit_cluster_ols(
    frame: pd.DataFrame,
    outcome: str,
    score: str,
    subset: str,
    method: str = "missing_indicator",
    extra_scores: list[str] | None = None,
    multiplicity_family: str = "clinical_requested_family",
) -> tuple[dict[str, object], object]:
    extra_scores = extra_scores or []
    required = [outcome, score, *extra_scores]
    analysis = frame.loc[frame[required].notna().all(axis=1)].copy()
    if method == "complete_case":
        analysis = analysis.dropna(
            subset=NUMERIC_ADJUSTERS + CATEGORICAL_ADJUSTERS
        )
        strategy = "complete"
    elif method in {"missing_indicator", "imputed"}:
        strategy = "complete" if method == "imputed" else "indicator"
    else:
        raise ValueError(method)
    if len(analysis) < 50 or analysis["subject_id"].nunique() < 25:
        raise RuntimeError(f"Insufficient rows for {subset}: {len(analysis)}")
    x = design_matrix(analysis, [score, *extra_scores], strategy)
    fitted = sm.OLS(analysis[outcome].astype(float), x).fit(
        cov_type="cluster",
        cov_kwds={"groups": analysis["subject_id"].astype(int)},
    )
    coefficient = float(fitted.params[score]) * SCALE
    low, high = (fitted.conf_int().loc[score].astype(float) * SCALE).tolist()
    row = {
        "analysis": subset,
        "outcome": outcome,
        "score": score,
        "method": method,
        "n": int(len(analysis)),
        "subjects": int(analysis["subject_id"].nunique()),
        "effect_per_0_5_score": coefficient,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(fitted.pvalues[score]),
        "additional_score_adjusters": "|".join(extra_scores),
        "multiplicity_family": multiplicity_family,
    }
    return row, fitted


def load_clinical_frame() -> pd.DataFrame:
    scored = pd.read_parquet(
        RESTRICTED
        / "clinical_pairs_scored_biovilt_report_clinicalholdout.parquet"
    )
    scored = scored.loc[scored["pair_rank"].eq(1)].copy()
    fluid = pd.read_parquet(
        RESTRICTED / "clinical_pairs_primary_with_fluid_balance.parquet"
    )
    corrected = pd.read_parquet(
        REMEDIATION / "data" / "restricted" / "interval_output_components.parquet"
    )
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    fluid_columns = keys + [
        "interval_fluid_input_ml",
        "interval_fluid_output_ml",
        "interval_net_fluid_balance_ml",
        OUTCOME,
        "interval_output_ml_kg_h",
    ]
    fluid = fluid[fluid_columns].rename(
        columns={
            "interval_fluid_output_ml": "legacy_interval_fluid_output_ml",
            "interval_net_fluid_balance_ml": (
                "legacy_interval_net_fluid_balance_ml"
            ),
            OUTCOME: f"legacy_{OUTCOME}",
            "interval_output_ml_kg_h": "legacy_interval_output_ml_kg_h",
        }
    )
    corrected_columns = keys + [
        "interval_fluid_output_ml",
        "interval_net_fluid_balance_ml",
        OUTCOME,
        "interval_output_ml_kg_h",
        "interval_gu_irrigant_input_ml",
    ]
    frame = scored.merge(
        fluid, on=keys, how="inner", validate="one_to_one"
    ).merge(
        corrected[corrected_columns],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    frame = frame.loc[
        frame["weight_kg"].between(30, 300)
        & frame["loop_equivalent_between_cxrs"].between(1, 1000)
        & frame[OUTCOME].between(-10, 10)
    ].copy()
    frame["same_view"] = frame["view_position"].eq(
        frame["followup_view_position"]
    )
    frame["device_labels_complete"] = frame["support_devices"].notna() & frame[
        "followup_support_devices"
    ].notna()
    frame["strict_stable_device"] = frame["device_labels_complete"] & frame[
        "support_devices"
    ].eq(frame["followup_support_devices"])
    frame["strict_device_changed"] = frame["device_labels_complete"] & ~frame[
        "strict_stable_device"
    ]
    return frame


def multiple_imputation(
    frame: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    analysis = frame.loc[
        frame[[OUTCOME, PAIRED_SCORE]].notna().all(axis=1)
    ].copy()
    imputation_columns = NUMERIC_ADJUSTERS + [OUTCOME, PAIRED_SCORE]
    matrix = analysis[imputation_columns].astype(float)
    estimates: list[dict[str, object]] = []
    for imputation_index in range(MI_REPLICATES):
        imputer = IterativeImputer(
            random_state=SEED + imputation_index,
            sample_posterior=True,
            max_iter=20,
            initial_strategy="median",
            skip_complete=True,
        )
        completed = pd.DataFrame(
            imputer.fit_transform(matrix),
            columns=imputation_columns,
            index=analysis.index,
        )
        imputed = analysis.copy()
        for column in NUMERIC_ADJUSTERS:
            imputed[column] = completed[column]
            observed = analysis[column].dropna()
            if column in {
                "edema",
                "pleural_effusion",
                "support_devices",
                "followup_support_devices",
                "baseline_support_level",
            } and not observed.empty:
                imputed[column] = (
                    imputed[column]
                    .round()
                    .clip(lower=float(observed.min()), upper=float(observed.max()))
                )
        for column in CATEGORICAL_ADJUSTERS:
            imputed[column] = (
                imputed[column].astype("string").fillna("Unknown")
            )
        row, fitted = fit_cluster_ols(
            imputed,
            OUTCOME,
            PAIRED_SCORE,
            subset=f"multiple_imputation_{imputation_index + 1}",
            method="imputed",
        )
        raw_beta = float(fitted.params[PAIRED_SCORE]) * SCALE
        raw_variance = float(fitted.cov_params().loc[PAIRED_SCORE, PAIRED_SCORE]) * (
            SCALE**2
        )
        estimates.append(
            {
                "imputation": imputation_index + 1,
                "effect_per_0_5_score": raw_beta,
                "within_variance": raw_variance,
                "standard_error": math.sqrt(raw_variance),
                "n": row["n"],
                "subjects": row["subjects"],
            }
        )
    estimate_frame = pd.DataFrame(estimates)
    q_bar = float(estimate_frame["effect_per_0_5_score"].mean())
    u_bar = float(estimate_frame["within_variance"].mean())
    between = float(
        estimate_frame["effect_per_0_5_score"].var(ddof=1)
    )
    total_variance = u_bar + (1 + 1 / MI_REPLICATES) * between
    standard_error = math.sqrt(total_variance)
    if between <= 1e-15:
        degrees_freedom = math.inf
        critical = float(stats.norm.ppf(0.975))
        p_value = float(2 * stats.norm.sf(abs(q_bar / standard_error)))
    else:
        ratio = u_bar / ((1 + 1 / MI_REPLICATES) * between)
        degrees_freedom = float((MI_REPLICATES - 1) * (1 + ratio) ** 2)
        critical = float(stats.t.ppf(0.975, degrees_freedom))
        p_value = float(
            2 * stats.t.sf(abs(q_bar / standard_error), degrees_freedom)
        )
    pooled = {
        "analysis": "multiple_imputation_pooled",
        "outcome": OUTCOME,
        "score": PAIRED_SCORE,
        "method": f"rubin_rules_{MI_REPLICATES}_imputations",
        "n": int(len(analysis)),
        "subjects": int(analysis["subject_id"].nunique()),
        "effect_per_0_5_score": q_bar,
        "ci_low": q_bar - critical * standard_error,
        "ci_high": q_bar + critical * standard_error,
        "p_value": p_value,
        "additional_score_adjusters": "",
        "multiplicity_family": "clinical_requested_family",
        "within_variance": u_bar,
        "between_variance": between,
        "total_variance": total_variance,
        "degrees_freedom": degrees_freedom,
        "imputation_scope": (
            "Stochastic chained-equation imputation for numeric/ordinal "
            "adjusters; categorical missingness retained as explicit Unknown."
        ),
    }
    return pooled, estimate_frame


def clinical_associations(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    later = frame.loc[frame["anchor_year_group"].eq("2014 - 2016")].copy()
    rows: list[dict[str, object]] = []

    specifications = [
        ("overall_missing_indicator", later, OUTCOME, PAIRED_SCORE, "missing_indicator", []),
        ("overall_complete_case", later, OUTCOME, PAIRED_SCORE, "complete_case", []),
        (
            "paired_incremental_over_current",
            later,
            OUTCOME,
            PAIRED_SCORE,
            "missing_indicator",
            [CURRENT_SCORE],
        ),
        (
            "current_only",
            later,
            OUTCOME,
            CURRENT_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "device_labels_complete",
            later.loc[later["device_labels_complete"]],
            OUTCOME,
            PAIRED_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "strict_stable_device",
            later.loc[later["strict_stable_device"]],
            OUTCOME,
            PAIRED_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "device_label_missing",
            later.loc[~later["device_labels_complete"]],
            OUTCOME,
            PAIRED_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "same_view",
            later.loc[later["same_view"]],
            OUTCOME,
            PAIRED_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "edema_present_target_specific",
            later.loc[later["edema"].eq(1)],
            OUTCOME,
            EDEMA_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "effusion_present_target_specific",
            later.loc[later["pleural_effusion"].eq(1)],
            OUTCOME,
            EFFUSION_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "exact_interval_all_output",
            later,
            "interval_output_ml_kg_h",
            PAIRED_SCORE,
            "missing_indicator",
            [],
        ),
        (
            "first_24h_urine_different_window",
            later,
            "urine_output_24h_ml_kg",
            PAIRED_SCORE,
            "missing_indicator",
            [],
        ),
    ]
    for (
        name,
        subset,
        outcome,
        score,
        method,
        extra_scores,
    ) in specifications:
        row, _ = fit_cluster_ols(
            subset,
            outcome,
            score,
            subset=name,
            method=method,
            extra_scores=extra_scores,
        )
        rows.append(row)
    mi_pooled, mi_estimates = multiple_imputation(later)
    rows.append(mi_pooled)
    result = pd.DataFrame(rows)
    for method in ["holm", "fdr_bh"]:
        result[f"p_{method}"] = multipletests(
            result["p_value"].to_numpy(dtype=float), method=method
        )[1]
    result["direction_consistent_with_more_decongestion"] = (
        result["effect_per_0_5_score"] < 0
    )
    return result, mi_estimates


def incremental_performance(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    later = frame.loc[
        frame["anchor_year_group"].eq("2014 - 2016")
        & frame[[OUTCOME, PAIRED_SCORE, CURRENT_SCORE]].notna().all(axis=1)
    ].copy()
    model_scores = {
        "covariates": [],
        "covariates_plus_current": [CURRENT_SCORE],
        "covariates_plus_paired": [PAIRED_SCORE],
        "covariates_plus_both": [CURRENT_SCORE, PAIRED_SCORE],
    }
    rows: list[dict[str, object]] = []
    for model_name, score_columns in model_scores.items():
        x = design_matrix(later, score_columns, "indicator")
        fitted = sm.OLS(later[OUTCOME].astype(float), x).fit()
        prediction = fitted.predict(x)
        rows.append(
            {
                "evaluation": "in_sample",
                "seed": np.nan,
                "model": model_name,
                "n_train": int(len(later)),
                "n_test": int(len(later)),
                "r2": float(r2_score(later[OUTCOME], prediction)),
                "adjusted_r2": float(fitted.rsquared_adj),
                "rmse": float(
                    mean_squared_error(later[OUTCOME], prediction) ** 0.5
                ),
                "mae": float(mean_absolute_error(later[OUTCOME], prediction)),
            }
        )

    for split_index, seed in enumerate(range(SEED, SEED + 10), start=1):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=seed
        )
        train_index, test_index = next(
            splitter.split(later, groups=later["subject_id"])
        )
        train = later.iloc[train_index]
        test = later.iloc[test_index]
        for model_name, score_columns in model_scores.items():
            numeric = NUMERIC_ADJUSTERS + score_columns
            categorical = CATEGORICAL_ADJUSTERS
            preprocess = ColumnTransformer(
                [
                    (
                        "numeric",
                        SimpleImputer(strategy="median", add_indicator=True),
                        numeric,
                    ),
                    (
                        "categorical",
                        Pipeline(
                            [
                                (
                                    "imputer",
                                    SimpleImputer(
                                        strategy="constant",
                                        fill_value="Unknown",
                                    ),
                                ),
                                (
                                    "onehot",
                                    OneHotEncoder(
                                        handle_unknown="ignore",
                                        drop="first",
                                        sparse_output=False,
                                    ),
                                ),
                            ]
                        ),
                        categorical,
                    ),
                ],
                remainder="drop",
            )
            pipeline = Pipeline(
                [("preprocess", preprocess), ("regression", LinearRegression())]
            )
            pipeline.fit(train[numeric + categorical], train[OUTCOME])
            prediction = pipeline.predict(test[numeric + categorical])
            rows.append(
                {
                    "evaluation": "group_holdout",
                    "seed": seed,
                    "split": split_index,
                    "model": model_name,
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                    "train_subjects": int(train["subject_id"].nunique()),
                    "test_subjects": int(test["subject_id"].nunique()),
                    "subject_overlap": int(
                        len(
                            set(train["subject_id"].astype(int))
                            & set(test["subject_id"].astype(int))
                        )
                    ),
                    "r2": float(r2_score(test[OUTCOME], prediction)),
                    "adjusted_r2": np.nan,
                    "rmse": float(
                        mean_squared_error(test[OUTCOME], prediction) ** 0.5
                    ),
                    "mae": float(
                        mean_absolute_error(test[OUTCOME], prediction)
                    ),
                }
            )
    detail = pd.DataFrame(rows)
    baseline = detail.loc[detail["model"].eq("covariates"), [
        "evaluation",
        "seed",
        "r2",
        "rmse",
        "mae",
    ]].rename(
        columns={
            "r2": "baseline_r2",
            "rmse": "baseline_rmse",
            "mae": "baseline_mae",
        }
    )
    detail = detail.merge(
        baseline, on=["evaluation", "seed"], how="left", validate="many_to_one"
    )
    detail["delta_r2_vs_covariates"] = detail["r2"] - detail["baseline_r2"]
    detail["delta_rmse_vs_covariates"] = detail["rmse"] - detail[
        "baseline_rmse"
    ]
    detail["delta_mae_vs_covariates"] = detail["mae"] - detail["baseline_mae"]
    summary_rows: list[dict[str, object]] = []
    for (evaluation, model), subset in detail.groupby(["evaluation", "model"]):
        for metric in [
            "r2",
            "rmse",
            "mae",
            "delta_r2_vs_covariates",
            "delta_rmse_vs_covariates",
            "delta_mae_vs_covariates",
        ]:
            values = subset[metric].dropna().to_numpy(dtype=float)
            summary_rows.append(
                {
                    "evaluation": evaluation,
                    "model": model,
                    "metric": metric,
                    "n_splits": int(len(values)),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "ci_low": float(np.quantile(values, 0.025)),
                    "ci_high": float(np.quantile(values, 0.975)),
                }
            )
    return detail, pd.DataFrame(summary_rows)


def macro_auc(y: np.ndarray, probability: np.ndarray) -> float:
    return float(
        roc_auc_score(y, probability, multi_class="ovr", average="macro")
    )


def expert_bootstrap(
    frame: pd.DataFrame,
    y: np.ndarray,
    paired_probability: np.ndarray,
    current_probability: np.ndarray,
    seed: int,
) -> dict[str, object]:
    subjects = frame["subject_id"].astype(int).to_numpy()
    groups = {
        subject: np.flatnonzero(subjects == subject)
        for subject in np.unique(subjects)
    }
    unique_subjects = np.asarray(list(groups))
    rng = np.random.default_rng(seed)
    values = {
        "paired_auc": [],
        "current_auc": [],
        "auc_difference": [],
        "paired_balanced_accuracy": [],
        "current_balanced_accuracy": [],
    }
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(
            unique_subjects, size=len(unique_subjects), replace=True
        )
        index = np.concatenate([groups[int(subject)] for subject in sampled])
        if len(np.unique(y[index])) < 3:
            continue
        paired_auc = macro_auc(y[index], paired_probability[index])
        current_auc = macro_auc(y[index], current_probability[index])
        values["paired_auc"].append(paired_auc)
        values["current_auc"].append(current_auc)
        values["auc_difference"].append(paired_auc - current_auc)
        values["paired_balanced_accuracy"].append(
            balanced_accuracy_score(
                y[index], paired_probability[index].argmax(axis=1)
            )
        )
        values["current_balanced_accuracy"].append(
            balanced_accuracy_score(
                y[index], current_probability[index].argmax(axis=1)
            )
        )
    output: dict[str, object] = {"valid_bootstrap_replicates": len(values["auc_difference"])}
    for name, value in values.items():
        array = np.asarray(value, dtype=float)
        output[f"{name}_ci_low"] = float(np.quantile(array, 0.025))
        output[f"{name}_ci_high"] = float(np.quantile(array, 0.975))
    difference = np.asarray(values["auc_difference"], dtype=float)
    output["auc_difference_p_value"] = float(
        min(
            1.0,
            2
            * min(
                (np.count_nonzero(difference <= 0) + 1)
                / (len(difference) + 1),
                (np.count_nonzero(difference >= 0) + 1)
                / (len(difference) + 1),
            ),
        )
    )
    return output


def expert_quality_analysis() -> pd.DataFrame:
    predictions = pd.read_parquet(
        RESTRICTED
        / "expert_predictions_biovilt_report_clinicalholdout.parquet"
    )
    expert = pd.read_parquet(RESTRICTED / "expert_pairs.parquet")
    rows: list[dict[str, object]] = []
    for target, label_column, quality_column in [
        ("edema", "edema_progression", "edema_label_quality"),
        (
            "pleural_effusion",
            "pleural_effusion_progression",
            "pleural_effusion_label_quality",
        ),
    ]:
        key_columns = ["subject_id", "study_id", "dicom_id"]
        target_predictions = predictions.loc[
            predictions["target"].eq(target)
            & predictions[label_column].notna()
        ].copy()
        target_expert = expert.loc[
            expert[label_column].notna(),
            key_columns + [quality_column],
        ].copy()
        # A current image can have more than one eligible prior. The prediction
        # writer preserves expert-table order, so an occurrence index recovers
        # the exact pair-level quality stratum without discarding duplicates.
        target_predictions["_occurrence"] = target_predictions.groupby(
            key_columns, sort=False
        ).cumcount()
        target_expert["_occurrence"] = target_expert.groupby(
            key_columns, sort=False
        ).cumcount()
        target_frame = target_predictions.merge(
            target_expert,
            on=key_columns + ["_occurrence"],
            how="left",
            validate="one_to_one",
        )
        if target_frame[quality_column].isna().any():
            raise RuntimeError(f"Missing expert quality after pair-level merge: {target}")
        strata: list[tuple[str, pd.DataFrame]] = [("all", target_frame)]
        strata.extend(
            (
                str(quality),
                target_frame.loc[target_frame[quality_column].eq(quality)].copy(),
            )
            for quality in sorted(target_frame[quality_column].dropna().unique())
        )
        paired_columns = [
            f"prob_biovilt_report_clinicalholdout_paired_{label}"
            for label in CLASSES
        ]
        current_columns = [
            f"prob_biovilt_report_clinicalholdout_current_only_{label}"
            for label in CLASSES
        ]
        for stratum_index, (stratum, subset) in enumerate(strata):
            y = subset[label_column].map(CLASS_TO_INT).to_numpy(dtype=int)
            if len(subset) < 30 or len(np.unique(y)) < 3:
                continue
            paired = subset[paired_columns].to_numpy(dtype=float)
            current = subset[current_columns].to_numpy(dtype=float)
            bootstrap = expert_bootstrap(
                subset,
                y,
                paired,
                current,
                seed=SEED + stratum_index + (0 if target == "edema" else 100),
            )
            rows.append(
                {
                    "target": target,
                    "quality_stratum": stratum,
                    "n": int(len(subset)),
                    "subjects": int(subset["subject_id"].nunique()),
                    "class_counts": "|".join(
                        f"{name}:{int(np.count_nonzero(y == index))}"
                        for index, name in enumerate(CLASSES)
                    ),
                    "paired_macro_auroc": macro_auc(y, paired),
                    "paired_macro_auroc_ci_low": bootstrap[
                        "paired_auc_ci_low"
                    ],
                    "paired_macro_auroc_ci_high": bootstrap[
                        "paired_auc_ci_high"
                    ],
                    "current_macro_auroc": macro_auc(y, current),
                    "current_macro_auroc_ci_low": bootstrap[
                        "current_auc_ci_low"
                    ],
                    "current_macro_auroc_ci_high": bootstrap[
                        "current_auc_ci_high"
                    ],
                    "macro_auroc_difference": macro_auc(y, paired)
                    - macro_auc(y, current),
                    "macro_auroc_difference_ci_low": bootstrap[
                        "auc_difference_ci_low"
                    ],
                    "macro_auroc_difference_ci_high": bootstrap[
                        "auc_difference_ci_high"
                    ],
                    "paired_balanced_accuracy": float(
                        balanced_accuracy_score(y, paired.argmax(axis=1))
                    ),
                    "paired_balanced_accuracy_ci_low": bootstrap[
                        "paired_balanced_accuracy_ci_low"
                    ],
                    "paired_balanced_accuracy_ci_high": bootstrap[
                        "paired_balanced_accuracy_ci_high"
                    ],
                    "current_balanced_accuracy": float(
                        balanced_accuracy_score(y, current.argmax(axis=1))
                    ),
                    "current_balanced_accuracy_ci_low": bootstrap[
                        "current_balanced_accuracy_ci_low"
                    ],
                    "current_balanced_accuracy_ci_high": bootstrap[
                        "current_balanced_accuracy_ci_high"
                    ],
                    "difference_p_value": bootstrap[
                        "auc_difference_p_value"
                    ],
                    "bootstrap_replicates": bootstrap[
                        "valid_bootstrap_replicates"
                    ],
                    "bootstrap_unit": "subject",
                }
            )
    result = pd.DataFrame(rows)
    result["difference_p_holm"] = multipletests(
        result["difference_p_value"], method="holm"
    )[1]
    result["difference_p_fdr_bh"] = multipletests(
        result["difference_p_value"], method="fdr_bh"
    )[1]
    return result


def anchor_year_audit(scored: pd.DataFrame) -> dict[str, object]:
    subject_group_counts = scored.groupby("subject_id")[
        "anchor_year_group"
    ].nunique(dropna=False)
    shifted_year = pd.to_datetime(scored["cxr_time"]).dt.year
    supplemental_mapping = (
        REMEDIATION / "data" / "restricted" / "temporal_era_mapping.parquet"
    )
    return {
        "status": (
            "DATABASE_SUPPLEMENT_AVAILABLE"
            if supplemental_mapping.is_file()
            else "PARTIAL_IDENTIFIABILITY_BOUNDARY"
        ),
        "exact_anchor_year_available": "anchor_year" in scored.columns,
        "anchor_age_available": "anchor_age" in scored.columns,
        "supplemental_anchor_year_mapping_available": supplemental_mapping.is_file(),
        "supplemental_mapping_path": (
            supplemental_mapping.relative_to(PROJECT).as_posix()
            if supplemental_mapping.is_file()
            else None
        ),
        "available_temporal_fields": [
            column
            for column in [
                "anchor_year_group",
                "cxr_time",
                "followup_cxr_time",
                "intime",
                "outtime",
            ]
            if column in scored.columns
        ],
        "anchor_year_groups": scored["anchor_year_group"]
        .value_counts(dropna=False)
        .to_dict(),
        "subjects_with_more_than_one_anchor_group": int(
            (subject_group_counts > 1).sum()
        ),
        "shifted_cxr_year_min": int(shifted_year.min()),
        "shifted_cxr_year_max": int(shifted_year.max()),
        "exact_real_calendar_year_reconstructible": False,
        "reason": (
            "The restricted parquet preserves the three-year anchor_year_group "
            "but not patients.anchor_year or anchor_age. Shifted event dates alone "
            "cannot recover an exact real calendar year. The database supplement "
            "combines patients.anchor_year with the group bounds to recover a "
            "possible three-year original-calendar interval."
        ),
        "permitted_inference": (
            "With the supplement, classify only pairs whose complete possible "
            "year interval lies before or after the 2013/2014 boundary; retain "
            "boundary-crossing pairs as ambiguous."
        ),
    }


def source_field_audit(scored: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    event_names = {
        "outputevents.csv",
        "outputevents.csv.gz",
        "outputevents.parquet",
        "procedureevents.csv",
        "procedureevents.csv.gz",
        "procedureevents.parquet",
        "d_items.csv",
        "d_items.csv.gz",
        "d_items.parquet",
        "patients.csv",
        "patients.csv.gz",
        "patients.parquet",
    }
    local_event_files: list[str] = []
    configured_root = os.environ.get("PHYSIONET_DATA_ROOT") or os.environ.get(
        "MIMIC_IV_ROOT"
    )
    local_event_scan_status = "NOT_RUN_NO_DATA_ROOT_CONFIGURED"
    if configured_root:
        physionet_root = Path(configured_root).expanduser().resolve()
        if physionet_root.is_dir():
            local_event_scan_status = "COMPLETE"
            for path in physionet_root.rglob("*"):
                if not path.is_file() or path.name.lower() not in event_names:
                    continue
                relative = path.relative_to(physionet_root).as_posix()
                lower = relative.lower()
                if (
                    "mimiciv" in lower
                    or "mimic-iv" in lower
                    or "mimic_iv" in lower
                ):
                    local_event_files.append(relative)
        else:
            local_event_scan_status = "CONFIGURED_DATA_ROOT_NOT_FOUND"
    local_event_files.sort()
    output_sql = (PROJECT / "scripts" / "extract_interval_fluid_balance.py").read_text(
        encoding="utf-8"
    )
    procedure_tokens = [
        "rrt",
        "dialysis",
        "thorac",
        "chest_tube",
        "procedure",
        "itemid",
    ]
    columns_lower = {column.lower() for column in scored.columns}
    field_audit = {
        "status": "PREEXISTING_RESTRICTED_SNAPSHOT_ONLY",
        "scope_note": (
            "This audit records only the fields available to this script at run "
            "time. A separately authenticated database re-query can supersede "
            "these event-level limitations and should be integrated as a "
            "supplemental remediation result."
        ),
        "restricted_clinical_columns": int(len(scored.columns)),
        "database_password_environment_loaded": bool(
            os.getenv("PHYSIONET_PGPASSWORD") or os.getenv("PGPASSWORD")
        ),
        "local_event_file_scan_status": local_event_scan_status,
        "local_event_level_files_found": local_event_files,
        "event_level_output_itemid_available_in_restricted_data": "itemid"
        in columns_lower,
        "procedure_or_rrt_fields_available": {
            token: any(token in column for column in columns_lower)
            for token in procedure_tokens[:-1]
        },
        "exact_interval_total_output_available": (
            "interval_fluid_output_ml" in columns_lower
        ),
        "first_24h_urine_available": "urine_output_24h_ml" in columns_lower,
        "extractor_query_retains_itemid_in_output": (
            "SELECT stay_id, charttime, value" not in output_sql
            and "select stay_id,charttime,value" not in output_sql.lower()
        ),
        "database_requery_attempted": False,
        "database_requery_reason": (
            "No database credential environment variable is loaded; no credential "
            "was requested, read, or exposed by this remediation."
        ),
        "supplemental_database_requery_available": (
            QA / "interval_output_component_extraction_audit.json"
        ).is_file(),
        "supplemental_database_requery_audit": (
            "qa/interval_output_component_extraction_audit.json"
            if (QA / "interval_output_component_extraction_audit.json").is_file()
            else None
        ),
    }
    components = pd.DataFrame(
        [
            {
                "requested_component": "exact_interval_total_output",
                "status": "AVAILABLE",
                "evidence": "interval_fluid_output_ml and interval_output_ml_kg_h",
                "valid_use": "All output events combined over the CXR-to-CXR interval.",
            },
            {
                "requested_component": "exact_interval_urine_output",
                "status": "NOT_AVAILABLE_IN_PREEXISTING_SNAPSHOT",
                "evidence": (
                    "Restricted data contain only first-24h derived urine output; "
                    "interval output rows no longer retain itemid."
                ),
                "valid_use": "Do not substitute the first-24h measure for the exact interval.",
            },
            {
                "requested_component": "exact_interval_non_urine_output",
                "status": "NOT_AVAILABLE_IN_PREEXISTING_SNAPSHOT",
                "evidence": (
                    "Cannot subtract a 24h urine window from a variable-length exact "
                    "CXR interval; output item classes are unavailable."
                ),
                "valid_use": "No derived non-urine estimate was created.",
            },
            {
                "requested_component": "RRT_exclusion",
                "status": "NOT_AVAILABLE_IN_PREEXISTING_SNAPSHOT",
                "evidence": "No RRT/dialysis event field or local procedureevents file.",
                "valid_use": "Requires event-level database re-query.",
            },
            {
                "requested_component": "thoracic_drainage_exclusion",
                "status": "NOT_AVAILABLE_IN_PREEXISTING_SNAPSHOT",
                "evidence": (
                    "No procedure itemid, chest-tube output class, or local "
                    "procedureevents/d_items file."
                ),
                "valid_use": "Requires event-level database re-query and code-list audit.",
            },
            {
                "requested_component": "other_procedure_exclusion",
                "status": "NOT_AVAILABLE_IN_PREEXISTING_SNAPSHOT",
                "evidence": "No procedureevents rows or item-level output labels.",
                "valid_use": "Requires prespecified procedure code lists and database access.",
            },
        ]
    )
    return field_audit, components


def output_summary(
    clinical_results: pd.DataFrame,
    incremental_summary: pd.DataFrame,
    quality: pd.DataFrame,
    later_rows: int,
) -> None:
    lookup = clinical_results.set_index("analysis")
    primary = lookup.loc["overall_missing_indicator"]
    complete = lookup.loc["overall_complete_case"]
    imputed = lookup.loc["multiple_imputation_pooled"]
    strict = lookup.loc["strict_stable_device"]
    edema = lookup.loc["edema_present_target_specific"]
    effusion = lookup.loc["effusion_present_target_specific"]
    paired_cv = incremental_summary.loc[
        (incremental_summary["evaluation"].eq("group_holdout"))
        & (incremental_summary["model"].eq("covariates_plus_paired"))
        & (incremental_summary["metric"].eq("delta_r2_vs_covariates"))
    ].iloc[0]
    lines = [
        "# Statistical remediation summary",
        "",
        f"* Held-out anchor-group rows: {later_rows:,}.",
        (
            f"* Primary adjusted association: {primary.effect_per_0_5_score:.3f} "
            f"({primary.ci_low:.3f} to {primary.ci_high:.3f}) mL/kg/h per "
            "0.5 score."
        ),
        (
            f"* Complete-case: n={int(complete.n)}, "
            f"{complete.effect_per_0_5_score:.3f} "
            f"({complete.ci_low:.3f} to {complete.ci_high:.3f})."
        ),
        (
            f"* Multiple imputation: n={int(imputed.n)}, "
            f"{imputed.effect_per_0_5_score:.3f} "
            f"({imputed.ci_low:.3f} to {imputed.ci_high:.3f})."
        ),
        (
            f"* Strict known-and-unchanged device labels: n={int(strict.n)}, "
            f"{strict.effect_per_0_5_score:.3f} "
            f"({strict.ci_low:.3f} to {strict.ci_high:.3f})."
        ),
        (
            f"* Target-specific edema: n={int(edema.n)}, "
            f"{edema.effect_per_0_5_score:.3f} "
            f"({edema.ci_low:.3f} to {edema.ci_high:.3f})."
        ),
        (
            f"* Target-specific effusion: n={int(effusion.n)}, "
            f"{effusion.effect_per_0_5_score:.3f} "
            f"({effusion.ci_low:.3f} to {effusion.ci_high:.3f})."
        ),
        (
            f"* Group-holdout incremental R2 for paired score: "
            f"{paired_cv['mean']:.4f} "
            f"(split range {paired_cv.ci_low:.4f} to {paired_cv.ci_high:.4f})."
        ),
        (
            f"* Expert quality strata analysed with subject-clustered bootstrap: "
            f"{len(quality)} target/quality rows."
        ),
    ]
    supplement_path = RESULTS / "event_component_calendar_sensitivity.csv"
    if supplement_path.is_file():
        supplement = pd.read_csv(supplement_path).set_index("analysis")
        urine = supplement.loc["anchor_group_later_official_urine_output"]
        nonurine = supplement.loc["anchor_group_later_nonurine_output"]
        excluded = supplement.loc[
            "anchor_group_later_net_balance_exclude_any_rrt_or_thoracic"
        ]
        calendar = supplement.loc["calendar_later_unambiguous_net_balance"]
        lines.extend(
            [
                (
                    f"* Exact-interval official urine output: "
                    f"{urine.effect_per_0_5_score:.3f} "
                    f"({urine.ci_low:.3f} to {urine.ci_high:.3f})."
                ),
                (
                    f"* Exact-interval non-urine output: "
                    f"{nonurine.effect_per_0_5_score:.3f} "
                    f"({nonurine.ci_low:.3f} to {nonurine.ci_high:.3f})."
                ),
                (
                    f"* Excluding all RRT/thoracic interventions: "
                    f"n={int(excluded.n)}, {excluded.effect_per_0_5_score:.3f} "
                    f"({excluded.ci_low:.3f} to {excluded.ci_high:.3f})."
                ),
                (
                    f"* Unambiguous calendar-later pairs: n={int(calendar.n)}, "
                    f"{calendar.effect_per_0_5_score:.3f} "
                    f"({calendar.ci_low:.3f} to {calendar.ci_high:.3f})."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "Database anchor_year plus anchor_year_group identifies a possible "
            "three-year original-calendar interval, not a unique year. Pairs "
            "crossing the 2013/2014 boundary remain explicitly ambiguous.",
        ]
    )
    (REMEDIATION / "RESULTS_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def build_manifest_and_assertions(
    frame: pd.DataFrame,
    clinical_results: pd.DataFrame,
    quality: pd.DataFrame,
) -> None:
    result_files = sorted(
        [
            path
            for path in REMEDIATION.rglob("*")
            if path.is_file()
            and path.name not in {"output_manifest.json", "validation_assertions.json"}
        ],
        key=lambda path: path.as_posix(),
    )
    manifest = [
        {
            "path": path.relative_to(PROJECT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in result_files
    ]
    write_json(QA / "output_manifest.json", manifest)
    checks = {
        "heldout_rows_equal_998": int(
            frame["anchor_year_group"].eq("2014 - 2016").sum()
        )
        == 998,
        "complete_case_smaller_than_primary": int(
            clinical_results.loc[
                clinical_results["analysis"].eq("overall_complete_case"), "n"
            ].iloc[0]
        )
        < int(
            clinical_results.loc[
                clinical_results["analysis"].eq("overall_missing_indicator"), "n"
            ].iloc[0]
        ),
        "multiple_imputation_uses_all_primary_rows": int(
            clinical_results.loc[
                clinical_results["analysis"].eq("multiple_imputation_pooled"), "n"
            ].iloc[0]
        )
        == int(
            clinical_results.loc[
                clinical_results["analysis"].eq("overall_missing_indicator"), "n"
            ].iloc[0]
        ),
        "strict_device_subset_has_complete_labels": bool(
            frame.loc[frame["strict_stable_device"], "device_labels_complete"].all()
        ),
        "clinical_adjusted_p_values_bounded": bool(
            clinical_results[["p_holm", "p_fdr_bh"]]
            .ge(0)
            .all(axis=None)
            and clinical_results[["p_holm", "p_fdr_bh"]]
            .le(1)
            .all(axis=None)
        ),
        "quality_adjusted_p_values_bounded": bool(
            quality[["difference_p_holm", "difference_p_fdr_bh"]]
            .ge(0)
            .all(axis=None)
            and quality[["difference_p_holm", "difference_p_fdr_bh"]]
            .le(1)
            .all(axis=None)
        ),
        "no_subject_overlap_in_group_holdout": bool(
            (
                pd.read_csv(RESULTS / "incremental_model_performance.csv")
                .loc[lambda value: value["evaluation"].eq("group_holdout"), "subject_overlap"]
                .fillna(0)
                .eq(0)
            ).all()
        ),
    }
    write_json(
        QA / "validation_assertions.json",
        {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks,
        },
    )
    if not all(checks.values()):
        raise RuntimeError(f"Validation assertions failed: {checks}")


def main() -> None:
    np.random.seed(SEED)
    frame = load_clinical_frame()
    clinical_results, mi_estimates = clinical_associations(frame)
    clinical_results.to_csv(
        RESULTS / "clinical_robustness_associations.csv", index=False
    )
    mi_estimates.to_csv(
        RESULTS / "multiple_imputation_estimates.csv", index=False
    )

    incremental_detail, incremental_summary = incremental_performance(frame)
    incremental_detail.to_csv(
        RESULTS / "incremental_model_performance.csv", index=False
    )
    incremental_summary.to_csv(
        RESULTS / "incremental_model_summary.csv", index=False
    )

    quality = expert_quality_analysis()
    quality.to_csv(
        RESULTS / "expert_label_quality_stratified.csv", index=False
    )

    scored = pd.read_parquet(
        RESTRICTED
        / "clinical_pairs_scored_biovilt_report_clinicalholdout.parquet"
    )
    write_json(QA / "anchor_year_identifiability_audit.json", anchor_year_audit(scored))
    field_audit, components = source_field_audit(frame)
    write_json(QA / "source_field_availability.json", field_audit)
    components.to_csv(RESULTS / "output_procedure_feasibility.csv", index=False)

    device_counts = (
        frame.loc[frame["anchor_year_group"].eq("2014 - 2016")]
        .assign(
            device_label_status=lambda value: np.select(
                [
                    value["strict_stable_device"],
                    value["strict_device_changed"],
                ],
                ["complete_stable", "complete_changed"],
                default="one_or_both_missing",
            )
        )["device_label_status"]
        .value_counts()
        .rename_axis("device_label_status")
        .reset_index(name="n")
    )
    device_counts.to_csv(
        RESULTS / "strict_device_subset_counts.csv", index=False
    )

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "multiple_imputations": MI_REPLICATES,
    }
    write_json(QA / "environment.json", environment)
    later_rows = int(frame["anchor_year_group"].eq("2014 - 2016").sum())
    output_summary(
        clinical_results, incremental_summary, quality, later_rows
    )
    build_manifest_and_assertions(frame, clinical_results, quality)
    print(clinical_results.to_string(index=False), flush=True)
    print(
        json.dumps(
            {
                "status": "PASS",
                "heldout_rows": later_rows,
                "results_directory": str(RESULTS),
                "qa_directory": str(QA),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
