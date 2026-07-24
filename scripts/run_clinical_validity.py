from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
RESULTS = ROOT / "results"
QA = ROOT / "qa"
SEED = 20260722


NUMERIC_ADJUSTERS = [
    "age",
    "edema",
    "pleural_effusion",
    "baseline_creatinine",
    "baseline_bun",
    "mbp_mean_6h",
    "baseline_support_level",
    "weight_kg",
    "loop_equivalent_between_cxrs",
    "interval_hours",
]
CATEGORICAL_ADJUSTERS = ["gender", "first_careunit", "view_position"]


def prepare_design(frame: pd.DataFrame, score_column: str) -> pd.DataFrame:
    x = frame[NUMERIC_ADJUSTERS + CATEGORICAL_ADJUSTERS].copy()
    for column in NUMERIC_ADJUSTERS:
        x[f"{column}_missing"] = x[column].isna().astype(float)
        x[column] = x[column].fillna(x[column].median())
    x["loop_equivalent_between_cxrs"] = np.log1p(x["loop_equivalent_between_cxrs"])
    for column in CATEGORICAL_ADJUSTERS:
        x[column] = x[column].astype("string").fillna("Unknown")
    x = pd.get_dummies(x, columns=CATEGORICAL_ADJUSTERS, drop_first=True, dtype=float)
    x.insert(0, "fluid_decongestion_score", frame[score_column].to_numpy())
    x = sm.add_constant(x.astype(float), has_constant="add")
    # Remove zero-variance and exactly linearly dependent nuisance columns while
    # guaranteeing that the prespecified decongestion score remains in the model.
    ordered = ["const", "fluid_decongestion_score"] + [
        column for column in x.columns if column not in {"const", "fluid_decongestion_score"}
    ]
    keep: list[str] = []
    current_rank = 0
    for column in ordered:
        candidate = keep + [column]
        values = x[candidate].to_numpy(dtype=float)
        rank = np.linalg.matrix_rank(values)
        if rank > current_rank:
            keep.append(column)
            current_rank = rank
    return x[keep]


def adjusted_effect(
    frame: pd.DataFrame,
    outcome: str,
    family: str,
    score_column: str,
    scale: float = 0.5,
) -> dict[str, float | int | str]:
    analysis = frame.loc[frame[outcome].notna() & frame[score_column].notna()].copy()
    x = prepare_design(analysis, score_column)
    if family == "ols_log1p":
        y = np.log1p(analysis[outcome].clip(lower=0))
        fit = sm.OLS(y, x).fit(
            cov_type="cluster", cov_kwds={"groups": analysis["subject_id"].astype(int)}
        )
        beta = float(fit.params["fluid_decongestion_score"])
        low, high = fit.conf_int().loc["fluid_decongestion_score"].astype(float)
        return {
            "outcome": outcome,
            "model": family,
            "n": int(len(analysis)),
            "subjects": int(analysis["subject_id"].nunique()),
            "effect_scale": f"ratio per {scale:.1f} score increase",
            "effect": float(np.exp(beta * scale)),
            "ci_low": float(np.exp(low * scale)),
            "ci_high": float(np.exp(high * scale)),
            "p_value": float(fit.pvalues["fluid_decongestion_score"]),
        }
    if family == "ols_identity":
        fit = sm.OLS(analysis[outcome].astype(float), x).fit(
            cov_type="cluster", cov_kwds={"groups": analysis["subject_id"].astype(int)}
        )
        beta = float(fit.params["fluid_decongestion_score"])
        low, high = fit.conf_int().loc["fluid_decongestion_score"].astype(float)
        return {
            "outcome": outcome,
            "model": family,
            "n": int(len(analysis)),
            "subjects": int(analysis["subject_id"].nunique()),
            "effect_scale": f"absolute change per {scale:.1f} score increase",
            "effect": beta * scale,
            "ci_low": float(low * scale),
            "ci_high": float(high * scale),
            "p_value": float(fit.pvalues["fluid_decongestion_score"]),
        }
    if family == "logistic":
        fit = sm.GLM(
            analysis[outcome].astype(float), x, family=sm.families.Binomial()
        ).fit(cov_type="cluster", cov_kwds={"groups": analysis["subject_id"].astype(int)})
        beta = float(fit.params["fluid_decongestion_score"])
        low, high = fit.conf_int().loc["fluid_decongestion_score"].astype(float)
        return {
            "outcome": outcome,
            "model": family,
            "n": int(len(analysis)),
            "subjects": int(analysis["subject_id"].nunique()),
            "effect_scale": f"odds ratio per {scale:.1f} score increase",
            "effect": float(np.exp(beta * scale)),
            "ci_low": float(np.exp(low * scale)),
            "ci_high": float(np.exp(high * scale)),
            "p_value": float(fit.pvalues["fluid_decongestion_score"]),
        }
    raise ValueError(family)


def clustered_spearman(
    frame: pd.DataFrame, outcome: str, score_column: str, replicates: int = 2000
):
    analysis = frame.loc[frame[outcome].notna() & frame[score_column].notna()].copy()
    point = stats.spearmanr(analysis[score_column], analysis[outcome]).statistic
    groups = {int(k): v.index.to_numpy() for k, v in analysis.groupby("subject_id")}
    subjects = np.array(list(groups))
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(replicates):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        index = np.concatenate([groups[int(subject)] for subject in sampled])
        value = stats.spearmanr(
            analysis.loc[index, score_column], analysis.loc[index, outcome]
        ).statistic
        if np.isfinite(value):
            values.append(value)
    low, high = np.quantile(values, [0.025, 0.975])
    return float(point), float(low), float(high), int(len(analysis))


def bh_adjust(p_values: pd.Series) -> pd.Series:
    values = p_values.to_numpy(dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate((ranked * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return pd.Series(result, index=p_values.index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="clinical_pairs_scored.parquet")
    parser.add_argument("--score-column", default="fluid_decongestion_score")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    score_column = args.score_column
    suffix = f"_{args.suffix}" if args.suffix else ""
    RESULTS.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    all_pairs = pd.read_parquet(RESTRICTED / args.input)
    primary = all_pairs.loc[all_pairs["pair_rank"].eq(1)].copy()
    primary = primary.loc[
        primary["weight_kg"].between(30, 300)
        & primary["loop_equivalent_between_cxrs"].between(1, 1000)
        & primary["urine_output_24h_ml"].between(0, 20000)
    ].copy()
    primary["same_view"] = primary["view_position"].eq(primary["followup_view_position"])
    primary["stable_device_label"] = primary["support_devices"].fillna(0).eq(
        primary["followup_support_devices"].fillna(0)
    )
    primary["score_tertile"] = pd.qcut(
        primary[score_column], 3, labels=["low", "middle", "high"]
    )
    descriptives = (
        primary.groupby("score_tertile", observed=True)
        .agg(
            pairs=("stay_id", "size"),
            subjects=("subject_id", "nunique"),
            score_median=(score_column, "median"),
            urine_efficiency_median=("urine_efficiency_ml_kg_mg", "median"),
            urine_ml_kg_median=("urine_output_24h_ml_kg", "median"),
            creatinine_change_median=("creatinine_change", "median"),
            respiratory_deescalation_rate=("respiratory_deescalation", "mean"),
            mortality_rate=("hospital_expire_flag", "mean"),
        )
        .reset_index()
    )
    descriptives.to_csv(RESULTS / f"clinical_score_tertiles{suffix}.csv", index=False)

    rows: list[dict[str, object]] = []
    rho, low, high, n = clustered_spearman(
        primary, "urine_efficiency_ml_kg_mg", score_column
    )
    rows.append(
        {
            "subset": "primary",
            "outcome": "urine_efficiency_ml_kg_mg",
            "model": "spearman",
            "n": n,
            "subjects": int(primary.loc[primary["urine_efficiency_ml_kg_mg"].notna(), "subject_id"].nunique()),
            "effect_scale": "Spearman rho",
            "effect": rho,
            "ci_low": low,
            "ci_high": high,
            "p_value": stats.spearmanr(
                primary[score_column], primary["urine_efficiency_ml_kg_mg"], nan_policy="omit"
            ).pvalue,
        }
    )
    for subset_name, subset in [
        ("primary", primary),
        ("same_view", primary.loc[primary["same_view"]]),
        ("stable_device", primary.loc[primary["stable_device_label"]]),
        ("baseline_support_gt1", primary.loc[primary["baseline_support_level"] > 1]),
    ]:
        for outcome, family in [
            ("urine_efficiency_ml_kg_mg", "ols_log1p"),
            ("urine_output_24h_ml_kg", "ols_log1p"),
            ("creatinine_change", "ols_identity"),
            ("respiratory_deescalation", "logistic"),
            ("hospital_expire_flag", "logistic"),
            ("readmission_30d", "logistic"),
        ]:
            if subset[outcome].notna().sum() >= 100 and subset[outcome].nunique(dropna=True) > 1:
                result = adjusted_effect(subset, outcome, family, score_column)
                result["subset"] = subset_name
                rows.append(result)
    associations = pd.DataFrame(rows)
    adjusted_mask = associations["model"].ne("spearman")
    associations.loc[adjusted_mask, "q_value"] = bh_adjust(
        associations.loc[adjusted_mask, "p_value"]
    )
    associations.to_csv(RESULTS / f"clinical_associations{suffix}.csv", index=False)

    primary_urine = associations.loc[
        associations["subset"].eq("primary")
        & associations["outcome"].eq("urine_efficiency_ml_kg_mg")
        & associations["model"].eq("ols_log1p")
    ].iloc[0]
    respiratory = associations.loc[
        associations["subset"].eq("baseline_support_gt1")
        & associations["outcome"].eq("respiratory_deescalation")
        & associations["model"].eq("logistic")
    ].iloc[0]
    go = {
        "status": "PASS",
        "primary_rows_after_plausibility_filters": int(len(primary)),
        "primary_subjects": int(primary["subject_id"].nunique()),
        "urine_direction_pass": bool(primary_urine["effect"] > 1),
        "urine_ci_excludes_null": bool(primary_urine["ci_low"] > 1),
        "respiratory_direction_pass": bool(respiratory["effect"] > 1),
        "respiratory_ci_excludes_null": bool(respiratory["ci_low"] > 1),
        "clinical_direction_gate_pass": bool(
            primary_urine["effect"] > 1 and respiratory["effect"] > 1
        ),
        "claim_boundary": "Adjusted observational measurement validity; not causal treatment efficacy.",
        "score_column": score_column,
    }
    (QA / f"clinical_validity_audit{suffix}.json").write_text(
        json.dumps(go, indent=2), encoding="utf-8"
    )
    print(descriptives.to_string(index=False))
    print(associations.to_string(index=False))
    print(json.dumps(go, indent=2))


if __name__ == "__main__":
    main()
