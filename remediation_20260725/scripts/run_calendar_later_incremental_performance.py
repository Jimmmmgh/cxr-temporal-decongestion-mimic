"""Out-of-sample incremental performance in the calendar-unambiguous later era."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
sys.path.insert(0, str(REMEDIATION / "scripts"))

from run_calendar_later_remediation import load_supplemented_frame  # noqa: E402
from run_statistical_remediation import (  # noqa: E402
    CATEGORICAL_ADJUSTERS,
    CURRENT_SCORE,
    NUMERIC_ADJUSTERS,
    OUTCOME,
    PAIRED_SCORE,
    SEED,
)


N_SPLITS = 10
TEST_SIZE = 0.20
LOG_DOSE = "log1p_loop_equivalent_between_cxrs"
COHORT = "calendar_later_unambiguous"
RANGE_TYPE = (
    "empirical_2.5th_to_97.5th_percentile_across_10_splits_"
    "not_confidence_interval"
)
MODEL_SCORES = {
    "covariates": [],
    "covariates_plus_current": [CURRENT_SCORE],
    "covariates_plus_paired": [PAIRED_SCORE],
    "covariates_plus_both": [CURRENT_SCORE, PAIRED_SCORE],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_features(score_columns: list[str]) -> list[str]:
    """Use the primary covariate set with the prespecified dose transform."""
    fixed = [
        LOG_DOSE if column == "loop_equivalent_between_cxrs" else column
        for column in NUMERIC_ADJUSTERS
    ]
    return fixed + score_columns


def make_pipeline(numeric: list[str]) -> Pipeline:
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
                CATEGORICAL_ADJUSTERS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [("preprocess", preprocess), ("regression", LinearRegression())]
    )


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    baseline = detail.loc[
        detail["model"].eq("covariates"),
        ["seed", "split", "r2", "rmse", "mae"],
    ].rename(
        columns={
            "r2": "baseline_r2",
            "rmse": "baseline_rmse",
            "mae": "baseline_mae",
        }
    )
    detail["delta_r2_vs_covariates"] = np.nan
    detail["delta_rmse_vs_covariates"] = np.nan
    detail["delta_mae_vs_covariates"] = np.nan
    merged = detail.merge(
        baseline,
        on=["seed", "split"],
        how="left",
        validate="many_to_one",
    )
    merged["delta_r2_vs_covariates"] = merged["r2"] - merged["baseline_r2"]
    merged["delta_rmse_vs_covariates"] = (
        merged["rmse"] - merged["baseline_rmse"]
    )
    merged["delta_mae_vs_covariates"] = (
        merged["mae"] - merged["baseline_mae"]
    )
    detail[
        [
            "delta_r2_vs_covariates",
            "delta_rmse_vs_covariates",
            "delta_mae_vs_covariates",
        ]
    ] = merged[
        [
            "delta_r2_vs_covariates",
            "delta_rmse_vs_covariates",
            "delta_mae_vs_covariates",
        ]
    ].to_numpy()

    rows: list[dict[str, object]] = []
    metrics = [
        "r2",
        "rmse",
        "mae",
        "delta_r2_vs_covariates",
        "delta_rmse_vs_covariates",
        "delta_mae_vs_covariates",
    ]
    for model, subset in detail.groupby("model", sort=True):
        for metric in metrics:
            values = subset[metric].to_numpy(dtype=float)
            rows.append(
                {
                    "cohort": COHORT,
                    "n_pairs": int(subset["cohort_n_pairs"].iloc[0]),
                    "subjects": int(subset["cohort_subjects"].iloc[0]),
                    "evaluation": "group_holdout",
                    "model": model,
                    "metric": metric,
                    "n_splits": int(len(values)),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "empirical_q025": float(np.quantile(values, 0.025)),
                    "empirical_q975": float(np.quantile(values, 0.975)),
                    "range_type": RANGE_TYPE,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    frame = load_supplemented_frame()
    later = frame.loc[frame["calendar_era"].eq("later_from_2014")].copy()
    required_scores = [OUTCOME, PAIRED_SCORE, CURRENT_SCORE]
    analysis = later.loc[later[required_scores].notna().all(axis=1)].copy()
    analysis[LOG_DOSE] = np.log1p(
        analysis["loop_equivalent_between_cxrs"].clip(lower=0)
    )

    rows: list[dict[str, object]] = []
    split_audit: list[dict[str, object]] = []
    for split_index, seed in enumerate(
        range(SEED, SEED + N_SPLITS), start=1
    ):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=TEST_SIZE,
            random_state=seed,
        )
        train_index, test_index = next(
            splitter.split(analysis, groups=analysis["subject_id"])
        )
        train = analysis.iloc[train_index].copy()
        test = analysis.iloc[test_index].copy()
        train_subjects = set(train["subject_id"].astype(int))
        test_subjects = set(test["subject_id"].astype(int))
        overlap = train_subjects & test_subjects
        split_audit.append(
            {
                "split": split_index,
                "seed": seed,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "train_subjects": int(len(train_subjects)),
                "test_subjects": int(len(test_subjects)),
                "subject_overlap": int(len(overlap)),
            }
        )

        for model_name, score_columns in MODEL_SCORES.items():
            numeric = numeric_features(score_columns)
            features = numeric + CATEGORICAL_ADJUSTERS
            pipeline = make_pipeline(numeric)
            pipeline.fit(train[features], train[OUTCOME])
            prediction = pipeline.predict(test[features])
            rows.append(
                {
                    "cohort": COHORT,
                    "evaluation": "group_holdout",
                    "seed": seed,
                    "split": split_index,
                    "model": model_name,
                    "cohort_n_pairs": int(len(analysis)),
                    "cohort_subjects": int(
                        analysis["subject_id"].nunique()
                    ),
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                    "train_subjects": int(len(train_subjects)),
                    "test_subjects": int(len(test_subjects)),
                    "subject_overlap": int(len(overlap)),
                    "r2": float(r2_score(test[OUTCOME], prediction)),
                    "rmse": float(
                        mean_squared_error(test[OUTCOME], prediction) ** 0.5
                    ),
                    "mae": float(
                        mean_absolute_error(test[OUTCOME], prediction)
                    ),
                    "loop_dose_transform": "log1p",
                    "numeric_missingness": (
                        "training-fold median imputation plus missingness "
                        "indicators"
                    ),
                    "categorical_missingness": (
                        "training-fold Unknown category plus one-hot encoding"
                    ),
                }
            )

    detail = pd.DataFrame(rows)
    summary = summarize(detail)
    performance_path = (
        RESULTS / "calendar_later_incremental_model_performance.csv"
    )
    summary_path = RESULTS / "calendar_later_incremental_model_summary.csv"
    detail.to_csv(performance_path, index=False)
    summary.to_csv(summary_path, index=False)

    split_frame = pd.DataFrame(split_audit)
    pair_keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    all_numeric = numeric_features([CURRENT_SCORE, PAIRED_SCORE])
    checks = {
        "cohort_is_calendar_later_unambiguous": bool(
            analysis["calendar_era"].eq("later_from_2014").all()
        ),
        "cohort_n_pairs_is_1422": int(len(analysis)) == 1422,
        "cohort_subjects_is_1280": int(
            analysis["subject_id"].nunique()
        )
        == 1280,
        "all_later_rows_have_required_outcome_and_scores": int(len(analysis))
        == int(len(later)),
        "pair_keys_are_unique": not analysis.duplicated(pair_keys).any(),
        "ten_splits_present": int(split_frame["split"].nunique()) == N_SPLITS,
        "expected_seed_sequence": split_frame["seed"].tolist()
        == list(range(SEED, SEED + N_SPLITS)),
        "four_models_per_split": bool(
            detail.groupby("split")["model"].nunique().eq(4).all()
        ),
        "all_split_subject_overlaps_zero": bool(
            split_frame["subject_overlap"].eq(0).all()
        ),
        "all_split_rows_partition_full_cohort": bool(
            (split_frame["n_train"] + split_frame["n_test"])
            .eq(len(analysis))
            .all()
        ),
        "all_split_subjects_partition_full_cohort": bool(
            (split_frame["train_subjects"] + split_frame["test_subjects"])
            .eq(analysis["subject_id"].nunique())
            .all()
        ),
        "raw_loop_dose_excluded_from_model_features": (
            "loop_equivalent_between_cxrs" not in all_numeric
        ),
        "log1p_loop_dose_in_model_features": LOG_DOSE in all_numeric,
        "log1p_values_exact": bool(
            np.allclose(
                analysis[LOG_DOSE].to_numpy(dtype=float),
                np.log1p(
                    analysis["loop_equivalent_between_cxrs"]
                    .clip(lower=0)
                    .to_numpy(dtype=float)
                ),
                rtol=0,
                atol=0,
            )
        ),
        "summary_uses_empirical_ranges_not_ci": bool(
            summary["range_type"].eq(RANGE_TYPE).all()
            and {"empirical_q025", "empirical_q975"}.issubset(summary.columns)
            and not {"ci_low", "ci_high"}.intersection(summary.columns)
        ),
        "all_output_metrics_finite": bool(
            np.isfinite(
                detail[
                    [
                        "r2",
                        "rmse",
                        "mae",
                        "delta_r2_vs_covariates",
                        "delta_rmse_vs_covariates",
                        "delta_mae_vs_covariates",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        ),
    }
    audit = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "cohort": {
            "definition": (
                "Entire possible original-calendar interval is 2014 or later."
            ),
            "n_pairs": int(len(analysis)),
            "subjects": int(analysis["subject_id"].nunique()),
        },
        "split_contract": {
            "method": "GroupShuffleSplit",
            "n_splits": N_SPLITS,
            "test_size": TEST_SIZE,
            "seeds": list(range(SEED, SEED + N_SPLITS)),
            "unit": "subject_id",
            "splits": split_audit,
        },
        "feature_contract": {
            "numeric_adjusters": numeric_features([]),
            "categorical_adjusters": CATEGORICAL_ADJUSTERS,
            "loop_equivalent_transform": (
                "log1p applied before fold-specific median imputation"
            ),
            "numeric_missingness": (
                "training-fold median imputation with missingness indicators"
            ),
            "categorical_missingness": (
                "training-fold Unknown category and one-hot encoding"
            ),
            "score_variants": MODEL_SCORES,
        },
        "range_contract": (
            "The 2.5th and 97.5th percentiles are empirical ranges across "
            "ten splits, not confidence intervals."
        ),
        "checks": checks,
        "outputs": {
            performance_path.relative_to(REMEDIATION).as_posix(): sha256(
                performance_path
            ),
            summary_path.relative_to(REMEDIATION).as_posix(): sha256(
                summary_path
            ),
        },
    }
    audit_path = QA / "calendar_later_incremental_model_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
    )
    if not all(checks.values()):
        raise RuntimeError(
            f"Calendar-later incremental performance failed: {checks}"
        )

    paired = summary.loc[
        summary["model"].eq("covariates_plus_paired")
        & summary["metric"].isin(
            ["delta_r2_vs_covariates", "delta_rmse_vs_covariates"]
        )
    ]
    print(paired.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
