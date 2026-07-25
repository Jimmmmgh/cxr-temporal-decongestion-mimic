"""Primary remediation analyses in the unambiguous original-calendar later era."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
OUT_RESTRICTED = REMEDIATION / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
sys.path.insert(0, str(REMEDIATION / "scripts"))

from run_statistical_remediation import (  # noqa: E402
    OUTCOME,
    PAIRED_SCORE,
    SCALE,
    design_matrix,
    fit_cluster_ols,
    load_clinical_frame,
    multiple_imputation,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_supplemented_frame() -> pd.DataFrame:
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    clinical = load_clinical_frame()
    components = pd.read_parquet(
        OUT_RESTRICTED / "interval_output_components.parquet"
    )
    era = pd.read_parquet(OUT_RESTRICTED / "temporal_era_mapping.parquet")
    component_columns = keys + [
        column
        for column in components.columns
        if column not in set(keys) | set(clinical.columns)
    ]
    frame = clinical.merge(
        components[component_columns],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    frame = frame.merge(
        era[
            keys
            + [
                "calendar_era",
                "pair_original_year_lower",
                "pair_original_year_upper",
            ]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    normalizer = frame["weight_kg"] * frame["interval_hours"]
    frame["interval_net_urine_only_ml_kg_h"] = (
        frame["interval_fluid_input_ml"]
        - frame["interval_urine_output_official_net_ml"]
    ) / normalizer
    frame["any_rrt_or_thoracic_intervention"] = (
        frame["rrt_active_during_interval"].astype(bool)
        | frame["thoracic_drain_output_positive"].astype(bool)
        | frame["chest_tube_placed_during_interval"].astype(bool)
    )
    required = [
        "calendar_era",
        "interval_urine_output_official_ml_kg_h",
        "interval_nonurine_output_ml_kg_h",
        "interval_net_urine_only_ml_kg_h",
    ]
    if frame[required].isna().any().any():
        raise RuntimeError(
            f"Supplemented frame contains missing values: "
            f"{frame[required].isna().sum().to_dict()}"
        )
    return frame


def unadjusted_clustered(
    frame: pd.DataFrame, subset_name: str
) -> dict[str, object]:
    analysis = frame.loc[
        frame[[OUTCOME, PAIRED_SCORE]].notna().all(axis=1)
    ].copy()
    x = sm.add_constant(
        analysis[[PAIRED_SCORE]].astype(float), has_constant="add"
    )
    fitted = sm.OLS(analysis[OUTCOME].astype(float), x).fit(
        cov_type="cluster",
        cov_kwds={"groups": analysis["subject_id"].astype(int)},
    )
    low, high = (
        fitted.conf_int().loc[PAIRED_SCORE].astype(float) * SCALE
    ).tolist()
    return {
        "analysis": subset_name,
        "outcome": OUTCOME,
        "score": PAIRED_SCORE,
        "method": "unadjusted_clustered_ols",
        "n": int(len(analysis)),
        "subjects": int(analysis["subject_id"].nunique()),
        "effect_per_0_5_score": float(fitted.params[PAIRED_SCORE]) * SCALE,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(fitted.pvalues[PAIRED_SCORE]),
        "additional_score_adjusters": "",
    }


def rcs_basis(
    values: pd.Series, knots: np.ndarray
) -> pd.DataFrame:
    x = values.to_numpy(dtype=float)
    first = float(knots[0])
    penultimate = float(knots[-2])
    last = float(knots[-1])
    denominator = (last - first) ** 2
    if denominator <= 0 or last <= penultimate:
        raise RuntimeError(f"Degenerate spline knots: {knots}")

    def truncated(value: np.ndarray, knot: float) -> np.ndarray:
        return np.maximum(value - knot, 0) ** 3

    output: dict[str, np.ndarray] = {}
    for index, knot in enumerate(knots[:-2], start=1):
        basis = (
            truncated(x, float(knot))
            - (last - float(knot))
            / (last - penultimate)
            * truncated(x, penultimate)
            + (penultimate - float(knot))
            / (last - penultimate)
            * truncated(x, last)
        ) / denominator
        output[f"score_rcs_nonlinear_{index}"] = basis
    return pd.DataFrame(output, index=values.index)


def spline_test(frame: pd.DataFrame) -> dict[str, object]:
    analysis = frame.loc[
        frame[[OUTCOME, PAIRED_SCORE]].notna().all(axis=1)
    ].copy()
    knots = np.quantile(
        analysis[PAIRED_SCORE].to_numpy(dtype=float),
        [0.05, 0.35, 0.65, 0.95],
    )
    basis = rcs_basis(analysis[PAIRED_SCORE], knots)
    for column in basis.columns:
        analysis[column] = basis[column]
    spline_columns = basis.columns.tolist()
    x = design_matrix(
        analysis, [PAIRED_SCORE, *spline_columns], "indicator"
    )
    fitted = sm.OLS(analysis[OUTCOME].astype(float), x).fit(
        cov_type="cluster",
        cov_kwds={"groups": analysis["subject_id"].astype(int)},
    )

    def joint_test(columns: list[str]) -> tuple[float, float, int]:
        retained = [column for column in columns if column in x.columns]
        restriction = np.zeros((len(retained), len(x.columns)))
        for row, column in enumerate(retained):
            restriction[row, x.columns.get_loc(column)] = 1.0
        tested = fitted.wald_test(restriction, use_f=False, scalar=True)
        return (
            float(tested.statistic),
            float(tested.pvalue),
            len(retained),
        )

    nonlinear_statistic, nonlinear_p, nonlinear_df = joint_test(spline_columns)
    overall_statistic, overall_p, overall_df = joint_test(
        [PAIRED_SCORE, *spline_columns]
    )
    return {
        "analysis": "calendar_later_adjusted_restricted_cubic_spline",
        "n": int(len(analysis)),
        "subjects": int(analysis["subject_id"].nunique()),
        "knot_percentiles": "5|35|65|95",
        "knots": "|".join(f"{value:.12g}" for value in knots),
        "nonlinear_basis_df": nonlinear_df,
        "nonlinearity_wald_chi2": nonlinear_statistic,
        "nonlinearity_p_value": nonlinear_p,
        "overall_score_df": overall_df,
        "overall_score_wald_chi2": overall_statistic,
        "overall_score_p_value": overall_p,
        "covariance": "subject_cluster_robust",
        "adjustment": "same covariates and missing indicators as primary model",
        "analysis_tier": "exploratory_shape_check",
        "multiplicity_family": "spline_nonlinearity_single_test",
    }


def quartile_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    values = frame[PAIRED_SCORE].to_numpy(dtype=float)
    quantiles = np.quantile(values, [0, 0.25, 0.50, 0.75, 1.0])
    if not np.all(np.diff(quantiles) > 0):
        raise RuntimeError(f"Non-unique score quartile cutpoints: {quantiles}")
    frame = frame.copy()
    frame["score_quartile"] = pd.cut(
        frame[PAIRED_SCORE],
        bins=[-np.inf, quantiles[1], quantiles[2], quantiles[3], np.inf],
        labels=["Q1", "Q2", "Q3", "Q4"],
        include_lowest=True,
        right=True,
    )
    rows: list[dict[str, object]] = []
    for index, label in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        subset = frame.loc[frame["score_quartile"].eq(label)]
        rows.append(
            {
                "score_quartile": label,
                "interval_rule": (
                    f"({quantiles[index]:.12g}, {quantiles[index + 1]:.12g}]"
                    if index > 0
                    else f"[{quantiles[index]:.12g}, {quantiles[index + 1]:.12g}]"
                ),
                "lower_cutpoint": float(quantiles[index]),
                "upper_cutpoint": float(quantiles[index + 1]),
                "n": int(len(subset)),
                "subjects": int(subset["subject_id"].nunique()),
                "score_min": float(subset[PAIRED_SCORE].min()),
                "score_max": float(subset[PAIRED_SCORE].max()),
                "net_balance_median": float(subset[OUTCOME].median()),
                "net_balance_q1": float(subset[OUTCOME].quantile(0.25)),
                "net_balance_q3": float(subset[OUTCOME].quantile(0.75)),
                "official_urine_output_median": float(
                    subset["interval_urine_output_official_ml_kg_h"].median()
                ),
                "net_urine_only_median": float(
                    subset["interval_net_urine_only_ml_kg_h"].median()
                ),
            }
        )
    cutpoints = {
        "minimum": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "maximum": float(quantiles[4]),
        "assignment": "Right-closed quartiles; Q1 includes the minimum.",
    }
    return pd.DataFrame(rows), cutpoints


def apply_family_correction(result: pd.DataFrame) -> pd.DataFrame:
    result = result.copy()
    result["p_holm_within_family"] = np.nan
    result["p_fdr_bh_within_family"] = np.nan
    for _, index in result.groupby("multiplicity_family").groups.items():
        p_values = result.loc[index, "p_value"].to_numpy(dtype=float)
        family = str(result.loc[index, "multiplicity_family"].iloc[0])
        if family == "same_estimand_sensitivity_no_multiplicity":
            result.loc[index, "p_holm_within_family"] = p_values
            result.loc[index, "p_fdr_bh_within_family"] = p_values
        else:
            result.loc[index, "p_holm_within_family"] = multipletests(
                p_values, method="holm"
            )[1]
            result.loc[index, "p_fdr_bh_within_family"] = multipletests(
                p_values, method="fdr_bh"
            )[1]
    return result


def main() -> None:
    frame = load_supplemented_frame()
    later = frame.loc[frame["calendar_era"].eq("later_from_2014")].copy()
    discovery = frame.loc[
        frame["calendar_era"].eq("discovery_through_2013")
    ].copy()
    ambiguous = frame.loc[
        frame["calendar_era"].eq("ambiguous_2013_2014_boundary")
    ].copy()
    rows: list[dict[str, object]] = []

    later_adjusted, _ = fit_cluster_ols(
        later,
        OUTCOME,
        PAIRED_SCORE,
        subset="calendar_later_adjusted_primary",
        method="missing_indicator",
        multiplicity_family="calendar_era_adjusted_family",
    )
    later_adjusted.update(
        {
            "analysis_tier": "primary_remediation_association",
            "study_endpoint_status": "post_hoc_exploratory_construct_assessment",
        }
    )
    rows.append(later_adjusted)

    discovery_adjusted, _ = fit_cluster_ols(
        discovery,
        OUTCOME,
        PAIRED_SCORE,
        subset="calendar_discovery_adjusted_replication",
        method="missing_indicator",
        multiplicity_family="calendar_era_adjusted_family",
    )
    discovery_adjusted.update(
        {
            "analysis_tier": "era_stratified_adjusted_comparison",
            "study_endpoint_status": "post_hoc_exploratory_construct_assessment",
        }
    )
    rows.append(discovery_adjusted)

    later_unadjusted = unadjusted_clustered(
        later, "calendar_later_unadjusted_primary"
    )
    later_unadjusted.update(
        {
            "multiplicity_family": "same_estimand_sensitivity_no_multiplicity",
            "analysis_tier": "primary_supporting_unadjusted",
            "study_endpoint_status": "post_hoc_exploratory_construct_assessment",
        }
    )
    rows.append(later_unadjusted)

    later_complete_case, _ = fit_cluster_ols(
        later,
        OUTCOME,
        PAIRED_SCORE,
        subset="calendar_later_complete_case",
        method="complete_case",
        multiplicity_family="same_estimand_sensitivity_no_multiplicity",
    )
    later_complete_case.update(
        {
            "analysis_tier": "primary_complete_case_sensitivity",
            "study_endpoint_status": "post_hoc_exploratory_construct_assessment",
        }
    )
    rows.append(later_complete_case)

    pooled_mi, mi_estimates = multiple_imputation(later)
    pooled_mi["analysis"] = "calendar_later_multiple_imputation"
    pooled_mi.update(
        {
            "multiplicity_family": "same_estimand_sensitivity_no_multiplicity",
            "analysis_tier": "primary_missing_data_sensitivity",
            "study_endpoint_status": "post_hoc_exploratory_construct_assessment",
        }
    )
    rows.append(pooled_mi)
    mi_estimate_path = (
        RESULTS / "calendar_later_multiple_imputation_estimates.csv"
    )
    mi_estimates.to_csv(mi_estimate_path, index=False)

    combined_exclusion = later.loc[
        ~later["any_rrt_or_thoracic_intervention"]
    ]
    excluded_row, _ = fit_cluster_ols(
        combined_exclusion,
        OUTCOME,
        PAIRED_SCORE,
        subset="calendar_later_exclude_rrt_thoracic_chest_tube",
        method="missing_indicator",
        multiplicity_family="same_estimand_sensitivity_no_multiplicity",
    )
    excluded_row.update(
        {
            "analysis_tier": "primary_procedure_exclusion_sensitivity",
            "study_endpoint_status": "post_hoc_exploratory_construct_assessment",
        }
    )
    rows.append(excluded_row)

    device_rows: list[dict[str, object]] = []
    device_specifications = [
        (
            "calendar_later_device_labels_complete",
            later.loc[later["device_labels_complete"]],
            "device_labels_complete_adjusted_sensitivity",
            "Both baseline and follow-up device labels are observed.",
        ),
        (
            "calendar_later_strict_stable_device",
            later.loc[later["strict_stable_device"]],
            "strict_stable_device_adjusted_sensitivity",
            (
                "Both device labels are observed and exactly equal; missing "
                "labels are never filled or treated as zero."
            ),
        ),
        (
            "calendar_later_device_label_missing",
            later.loc[~later["device_labels_complete"]],
            "device_label_missing_adjusted_diagnostic",
            "At least one of baseline or follow-up device labels is missing.",
        ),
    ]
    for name, subset, tier, definition in device_specifications:
        device_row, _ = fit_cluster_ols(
            subset,
            OUTCOME,
            PAIRED_SCORE,
            subset=name,
            method="missing_indicator",
            multiplicity_family=(
                "same_estimand_device_sensitivity_no_multiplicity"
            ),
        )
        device_row.update(
            {
                "analysis_tier": tier,
                "study_endpoint_status": (
                    "post_hoc_same_estimand_device_sensitivity"
                ),
                "device_subset_definition": definition,
                "p_same_estimand_sensitivity": device_row["p_value"],
            }
        )
        device_rows.append(device_row)
    device_result = pd.DataFrame(device_rows)
    device_path = RESULTS / "calendar_later_device_sensitivity.csv"
    device_result.to_csv(device_path, index=False)

    for name, outcome, tier, expected_direction in [
        (
            "calendar_later_exact_official_urine_output",
            "interval_urine_output_official_ml_kg_h",
            "mechanistic_component_priority",
            "positive",
        ),
        (
            "calendar_later_net_urine_only",
            "interval_net_urine_only_ml_kg_h",
            "mechanistic_component_priority",
            "negative",
        ),
        (
            "calendar_later_nonurine_output_component",
            "interval_nonurine_output_ml_kg_h",
            "mechanistic_component_diagnostic",
            "positive",
        ),
    ]:
        row, _ = fit_cluster_ols(
            later,
            outcome,
            PAIRED_SCORE,
            subset=name,
            method="missing_indicator",
            multiplicity_family="calendar_later_component_family",
        )
        row.update(
            {
                "analysis_tier": tier,
                "study_endpoint_status": "post_hoc_exploratory_mechanism_check",
                "expected_direction": expected_direction,
            }
        )
        rows.append(row)

    result = apply_family_correction(pd.DataFrame(rows))
    result_path = RESULTS / "calendar_later_primary_remediation.csv"
    result.to_csv(result_path, index=False)

    quartiles, cutpoints = quartile_summary(later)
    quartile_path = RESULTS / "calendar_later_score_quartiles.csv"
    quartiles.to_csv(quartile_path, index=False)
    spline = pd.DataFrame([spline_test(later)])
    spline_path = RESULTS / "calendar_later_spline_test.csv"
    spline.to_csv(spline_path, index=False)

    era_counts = pd.DataFrame(
        [
            {
                "calendar_era": "later_from_2014",
                "n": int(len(later)),
                "subjects": int(later["subject_id"].nunique()),
                "inferential_use": "primary_remediation_and_sensitivity",
            },
            {
                "calendar_era": "discovery_through_2013",
                "n": int(len(discovery)),
                "subjects": int(discovery["subject_id"].nunique()),
                "inferential_use": "adjusted_era_stratified_comparison",
            },
            {
                "calendar_era": "ambiguous_2013_2014_boundary",
                "n": int(len(ambiguous)),
                "subjects": int(ambiguous["subject_id"].nunique()),
                "inferential_use": "count_only_no_inference",
            },
        ]
    )
    era_count_path = RESULTS / "calendar_era_inference_counts.csv"
    era_counts.to_csv(era_count_path, index=False)

    era_subjects = {
        "earlier": set(discovery["subject_id"].tolist()),
        "later": set(later["subject_id"].tolist()),
        "ambiguous": set(ambiguous["subject_id"].tolist()),
    }
    overlap_rows = [
        {
            "stratum_a": "earlier",
            "stratum_b": "later",
            "overlapping_patients": len(
                era_subjects["earlier"] & era_subjects["later"]
            ),
            "interpretation": (
                "Pair assignments are mutually exclusive, but estimates are not "
                "patient-independent across these two strata."
            ),
        },
        {
            "stratum_a": "earlier",
            "stratum_b": "ambiguous",
            "overlapping_patients": len(
                era_subjects["earlier"] & era_subjects["ambiguous"]
            ),
            "interpretation": (
                "Pair assignments are mutually exclusive; patients may contribute "
                "different eligible stays or pairs to different strata."
            ),
        },
        {
            "stratum_a": "later",
            "stratum_b": "ambiguous",
            "overlapping_patients": len(
                era_subjects["later"] & era_subjects["ambiguous"]
            ),
            "interpretation": (
                "Pair assignments are mutually exclusive; patients may contribute "
                "different eligible stays or pairs to different strata."
            ),
        },
    ]
    era_overlap = pd.DataFrame(overlap_rows)
    era_overlap_path = RESULTS / "calendar_era_patient_overlap_counts.csv"
    era_overlap.to_csv(era_overlap_path, index=False)

    checks = {
        "later_n": int(len(later)) == 1422,
        "discovery_n": int(len(discovery)) == 710,
        "ambiguous_n": int(len(ambiguous)) == 542,
        "earlier_later_patient_overlap_is_5": int(
            len(era_subjects["earlier"] & era_subjects["later"])
        )
        == 5,
        "earlier_ambiguous_patient_overlap_is_21": int(
            len(era_subjects["earlier"] & era_subjects["ambiguous"])
        )
        == 21,
        "later_ambiguous_patient_overlap_is_24": int(
            len(era_subjects["later"] & era_subjects["ambiguous"])
        )
        == 24,
        "ambiguous_not_in_inferential_results": not result["analysis"]
        .str.contains("ambiguous")
        .any(),
        "quartile_counts_sum_to_later": int(quartiles["n"].sum())
        == len(later),
        "quartile_cutpoints_strictly_increase": bool(
            np.all(
                np.diff(
                    [
                        cutpoints["minimum"],
                        cutpoints["q25"],
                        cutpoints["median"],
                        cutpoints["q75"],
                        cutpoints["maximum"],
                    ]
                )
                > 0
            )
        ),
        "multiple_imputation_uses_all_later_rows": int(
            result.loc[
                result["analysis"].eq(
                    "calendar_later_multiple_imputation"
                ),
                "n",
            ].iloc[0]
        )
        == len(later),
        "combined_exclusion_applied": int(
            result.loc[
                result["analysis"].eq(
                    "calendar_later_exclude_rrt_thoracic_chest_tube"
                ),
                "n",
            ].iloc[0]
        )
        < len(later),
        "device_complete_plus_missing_equals_later": int(
            len(later.loc[later["device_labels_complete"]])
            + len(later.loc[~later["device_labels_complete"]])
        )
        == len(later),
        "strict_stable_is_subset_of_device_complete": bool(
            later.loc[
                later["strict_stable_device"], "device_labels_complete"
            ].all()
        ),
        "strict_stable_has_no_missing_device_labels": bool(
            later.loc[
                later["strict_stable_device"],
                ["support_devices", "followup_support_devices"],
            ]
            .notna()
            .all(axis=None)
        ),
        "strict_stable_uses_exact_observed_equality": bool(
            later.loc[later["strict_stable_device"], "support_devices"]
            .eq(
                later.loc[
                    later["strict_stable_device"],
                    "followup_support_devices",
                ]
            )
            .all()
        ),
        "adjusted_p_values_bounded": bool(
            result[
                ["p_holm_within_family", "p_fdr_bh_within_family"]
            ]
            .ge(0)
            .all(axis=None)
            and result[
                ["p_holm_within_family", "p_fdr_bh_within_family"]
            ]
            .le(1)
            .all(axis=None)
        ),
    }
    audit = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "calendar_era_rule": (
            "Later if the entire possible original-year interval is >=2014; "
            "earlier if the entire interval is <=2013; crossing pairs count only "
            "and receive no inferential estimate. Pair assignments are mutually "
            "exclusive, but five patients contribute eligible pairs to both the "
            "earlier and later strata."
        ),
        "score_quartile_cutpoints": cutpoints,
        "multiplicity": {
            "calendar_era_adjusted_family": (
                "Holm and Benjamini-Hochberg across later and discovery "
                "adjusted estimates."
            ),
            "calendar_later_component_family": (
                "Holm and Benjamini-Hochberg across exact official urine, "
                "net-urine-only, and non-urine component outcomes."
            ),
                "same_estimand_sensitivity_no_multiplicity": (
                "Unadjusted, multiple-imputation, and joint procedure-exclusion "
                "models are robustness specifications of the same primary "
                    "estimand; adjusted p equals nominal p within each singleton."
                ),
                "same_estimand_device_sensitivity_no_multiplicity": (
                    "Device-complete, strict observed-and-equal device, and "
                    "device-missing specifications diagnose the same estimand; "
                    "nominal p values are retained without a second primary-family "
                    "multiplicity correction."
                ),
            },
        "outputs": {
            path.relative_to(REMEDIATION).as_posix(): sha256(path)
            for path in [
                result_path,
                quartile_path,
                spline_path,
                mi_estimate_path,
                era_count_path,
                era_overlap_path,
                device_path,
            ]
        },
    }
    audit_path = QA / "calendar_later_remediation_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if not all(checks.values()):
        raise RuntimeError(f"Calendar-later remediation failed: {checks}")
    print(result.to_string(index=False), flush=True)
    print(spline.to_string(index=False), flush=True)
    print(quartiles.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
