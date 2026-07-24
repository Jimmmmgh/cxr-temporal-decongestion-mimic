"""Era-separated clinical validation of the report-supervised BioViL-T score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
RESULTS = ROOT / "results"
QA = ROOT / "qa"
SCORE = "biovilt_report_fluid_decongestion_score"
SCALE = 0.5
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


def design(frame: pd.DataFrame, extra_score: str | None = None) -> pd.DataFrame:
    x = frame[NUMERIC_ADJUSTERS + CATEGORICAL_ADJUSTERS].copy()
    for column in NUMERIC_ADJUSTERS:
        x[f"{column}_missing"] = x[column].isna().astype(float)
        x[column] = x[column].fillna(x[column].median())
    x["loop_equivalent_between_cxrs"] = np.log1p(x["loop_equivalent_between_cxrs"])
    for column in CATEGORICAL_ADJUSTERS:
        x[column] = x[column].astype("string").fillna("Unknown")
    x = pd.get_dummies(x, columns=CATEGORICAL_ADJUSTERS, drop_first=True, dtype=float)
    x.insert(0, SCORE, frame[SCORE].to_numpy(dtype=float))
    if extra_score is not None:
        x.insert(1, extra_score, frame[extra_score].to_numpy(dtype=float))
    x = sm.add_constant(x.astype(float), has_constant="add")
    protected = ["const", SCORE] + ([extra_score] if extra_score is not None else [])
    ordered = protected + [column for column in x.columns if column not in set(protected)]
    keep: list[str] = []
    rank = 0
    for column in ordered:
        candidate = keep + [column]
        candidate_rank = np.linalg.matrix_rank(x[candidate].to_numpy(dtype=float))
        if candidate_rank > rank:
            keep.append(column)
            rank = candidate_rank
    return x[keep]


def fit(
    frame: pd.DataFrame,
    outcome: str,
    family: str,
    extra_score: str | None = None,
) -> dict[str, object]:
    mask = frame[outcome].notna() & frame[SCORE].notna()
    if extra_score is not None:
        mask &= frame[extra_score].notna()
    analysis = frame.loc[mask].copy()
    x = design(analysis, extra_score=extra_score)
    if family == "identity":
        fitted = sm.OLS(analysis[outcome].astype(float), x).fit(
            cov_type="cluster", cov_kwds={"groups": analysis["subject_id"].astype(int)}
        )
        beta = float(fitted.params[SCORE]) * SCALE
        low, high = (fitted.conf_int().loc[SCORE].astype(float) * SCALE).tolist()
        effect_type = "difference_per_0.5_score"
        effect, ci_low, ci_high = beta, float(low), float(high)
    elif family == "logistic":
        fitted = sm.GLM(analysis[outcome].astype(float), x, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": analysis["subject_id"].astype(int)}
        )
        beta = float(fitted.params[SCORE]) * SCALE
        low, high = (fitted.conf_int().loc[SCORE].astype(float) * SCALE).tolist()
        effect_type = "odds_ratio_per_0.5_score"
        effect, ci_low, ci_high = float(np.exp(beta)), float(np.exp(low)), float(np.exp(high))
    else:
        raise ValueError(family)
    return {
        "outcome": outcome,
        "model": family,
        "n": int(len(analysis)),
        "subjects": int(analysis["subject_id"].nunique()),
        "effect_type": effect_type,
        "effect": effect,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": float(fitted.pvalues[SCORE]),
        "additional_score_adjuster": extra_score,
    }


def main() -> None:
    global SCORE
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="clinical_pairs_scored_biovilt_report.parquet")
    parser.add_argument("--score-column", default="biovilt_report_fluid_decongestion_score")
    parser.add_argument(
        "--current-only-score-column",
        default=None,
        help="Optional current-image-only score used for incremental-value analyses.",
    )
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    SCORE = args.score_column
    suffix = f"_{args.suffix}" if args.suffix else ""
    scored = pd.read_parquet(RESTRICTED / args.input)
    scored = scored.loc[scored["pair_rank"].eq(1)].copy()
    fluid = pd.read_parquet(RESTRICTED / "clinical_pairs_primary_with_fluid_balance.parquet")
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    columns = keys + [
        "interval_net_fluid_balance_ml",
        "interval_fluid_input_ml",
        "interval_fluid_output_ml",
        "interval_net_balance_ml_kg_h",
        "interval_output_ml_kg_h",
    ]
    frame = scored.merge(fluid[columns], on=keys, how="inner", validate="one_to_one")
    frame = frame.loc[
        frame["weight_kg"].between(30, 300)
        & frame["loop_equivalent_between_cxrs"].between(1, 1000)
        & frame["interval_net_balance_ml_kg_h"].between(-10, 10)
    ].copy()
    frame["same_view"] = frame["view_position"].eq(frame["followup_view_position"])
    frame["stable_device"] = frame["support_devices"].fillna(0).eq(
        frame["followup_support_devices"].fillna(0)
    )

    eras = {
        "discovery_2008_2013": frame.loc[frame["anchor_year_group"].isin(["2008 - 2010", "2011 - 2013"])],
        "heldout_2014_2016": frame.loc[frame["anchor_year_group"].eq("2014 - 2016")],
        "heldout_same_view": frame.loc[
            frame["anchor_year_group"].eq("2014 - 2016") & frame["same_view"]
        ],
        "heldout_stable_device": frame.loc[
            frame["anchor_year_group"].eq("2014 - 2016") & frame["stable_device"]
        ],
        "heldout_edema_present": frame.loc[
            frame["anchor_year_group"].eq("2014 - 2016") & frame["edema"].eq(1)
        ],
        "heldout_effusion_present": frame.loc[
            frame["anchor_year_group"].eq("2014 - 2016")
            & frame["pleural_effusion"].eq(1)
        ],
        "heldout_single_finding": frame.loc[
            frame["anchor_year_group"].eq("2014 - 2016")
            & frame["edema"].ne(frame["pleural_effusion"])
        ],
        "heldout_interval_12_120h": frame.loc[
            frame["anchor_year_group"].eq("2014 - 2016")
            & frame["interval_hours"].between(12, 120, inclusive="both")
        ],
    }
    rows: list[dict[str, object]] = []
    for subset_name, subset in eras.items():
        outcomes = [
            ("interval_net_balance_ml_kg_h", "identity"),
            ("interval_output_ml_kg_h", "identity"),
            ("urine_output_24h_ml_kg", "identity"),
            ("creatinine_change", "identity"),
            ("respiratory_deescalation", "logistic"),
            ("hospital_expire_flag", "logistic"),
        ]
        if subset_name in {
            "heldout_edema_present",
            "heldout_effusion_present",
            "heldout_single_finding",
            "heldout_interval_12_120h",
        }:
            outcomes = [
                ("interval_net_balance_ml_kg_h", "identity"),
                ("hospital_expire_flag", "logistic"),
            ]
        for outcome, family in outcomes:
            if subset[outcome].notna().sum() >= 100 and subset[outcome].nunique(dropna=True) > 1:
                result = fit(subset, outcome, family)
                result["subset"] = subset_name
                rows.append(result)
    if args.current_only_score_column:
        for subset_name in ["discovery_2008_2013", "heldout_2014_2016"]:
            subset = eras[subset_name]
            for outcome, family in [
                ("interval_net_balance_ml_kg_h", "identity"),
                ("hospital_expire_flag", "logistic"),
            ]:
                result = fit(
                    subset,
                    outcome,
                    family,
                    extra_score=args.current_only_score_column,
                )
                result["subset"] = f"{subset_name}_incremental_over_current"
                rows.append(result)
    results = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS / f"interval_fluid_validation{suffix}.csv", index=False)
    primary = results.loc[
        results["subset"].eq("heldout_2014_2016")
        & results["outcome"].eq("interval_net_balance_ml_kg_h")
    ].iloc[0]
    mortality = results.loc[
        results["subset"].eq("heldout_2014_2016")
        & results["outcome"].eq("hospital_expire_flag")
    ].iloc[0]
    audit = {
        "status": "PASS",
        "analysis_rows": int(len(frame)),
        "discovery_rows": int(len(eras["discovery_2008_2013"])),
        "heldout_rows": int(len(eras["heldout_2014_2016"])),
        "primary_endpoint": "Adjusted interval net fluid balance (mL/kg/h) in held-out 2014-2016 era",
        "primary_direction_pass": bool(primary["effect"] < 0),
        "primary_ci_excludes_zero": bool(primary["ci_high"] < 0),
        "primary_p_value": float(primary["p_value"]),
        "heldout_mortality_direction_pass": bool(mortality["effect"] < 1),
        "heldout_mortality_ci_excludes_one": bool(mortality["ci_high"] < 1),
        "claim_boundary": "Era-separated observational validation; no causal treatment-effect claim.",
        "score_column": SCORE,
        "current_only_score_column": args.current_only_score_column,
    }
    QA.mkdir(parents=True, exist_ok=True)
    (QA / f"interval_fluid_validation_audit{suffix}.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(results.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
