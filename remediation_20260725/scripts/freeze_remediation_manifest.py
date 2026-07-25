"""Freeze aggregate remediation results for the PLOS v8 build contract."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
MANIFEST = REMEDIATION / "remediation_manifest.json"
INTERNAL_MANIFEST = QA / "output_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text_lf(path: Path) -> None:
    """Make byte-level aggregate hashes independent of checkout platform."""
    data = path.read_bytes()
    normalized = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if normalized != data:
        path.write_bytes(normalized)


def write_json_lf(path: Path, payload: object) -> None:
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def source_commit() -> str:
    candidates = [
        PROJECT,
        PROJECT / "public_github_release_20260724",
    ]
    for candidate in candidates:
        completed = subprocess.run(
            ["git", "-C", str(candidate), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        value = completed.stdout.strip()
        if completed.returncode == 0 and len(value) >= 7:
            return value
    return "local-workspace-no-git-20260725"


def aggregate_files(include_internal_manifest: bool) -> list[Path]:
    files = sorted(RESULTS.glob("*.csv"), key=lambda path: path.as_posix())
    files.extend(
        sorted(
            [
                path
                for path in QA.glob("*.json")
                if include_internal_manifest or path != INTERNAL_MANIFEST
            ],
            key=lambda path: path.as_posix(),
        )
    )
    return files


def result(path: str, analysis: str) -> pd.Series:
    return pd.read_csv(RESULTS / path).set_index("analysis").loc[analysis]


def main() -> None:
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    base_files = aggregate_files(include_internal_manifest=False)
    for path in base_files:
        normalize_text_lf(path)
    internal = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "scope": (
            "Aggregate remediation CSV and JSON outputs only. Restricted "
            "row-level derivatives are intentionally excluded."
        ),
        "files": {
            path.relative_to(REMEDIATION).as_posix(): sha256(path)
            for path in base_files
        },
    }
    write_json_lf(INTERNAL_MANIFEST, internal)

    clinical = result(
        "clinical_robustness_associations.csv",
        "overall_missing_indicator",
    )
    complete = result(
        "clinical_robustness_associations.csv",
        "overall_complete_case",
    )
    imputed = result(
        "clinical_robustness_associations.csv",
        "multiple_imputation_pooled",
    )
    strict = result(
        "clinical_robustness_associations.csv",
        "strict_stable_device",
    )
    event = pd.read_csv(
        RESULTS / "event_component_calendar_sensitivity.csv"
    ).set_index("analysis")
    event_audit = json.loads(
        (QA / "event_component_calendar_sensitivity_audit.json").read_text(
            encoding="utf-8"
        )
    )
    calendar = pd.read_csv(
        RESULTS / "calendar_later_primary_remediation.csv"
    ).set_index("analysis")
    calendar_quartiles = pd.read_csv(
        RESULTS / "calendar_later_score_quartiles.csv"
    )
    calendar_spline = pd.read_csv(
        RESULTS / "calendar_later_spline_test.csv"
    ).iloc[0]
    calendar_counts = pd.read_csv(
        RESULTS / "calendar_era_inference_counts.csv"
    ).set_index("calendar_era")
    calendar_overlap = pd.read_csv(
        RESULTS / "calendar_era_patient_overlap_counts.csv"
    ).set_index(["stratum_a", "stratum_b"])
    calendar_device = pd.read_csv(
        RESULTS / "calendar_later_device_sensitivity.csv"
    ).set_index("analysis")
    legacy_incremental = pd.read_csv(
        RESULTS / "incremental_model_summary.csv"
    )
    legacy_paired_incremental = legacy_incremental.loc[
        legacy_incremental["evaluation"].eq("group_holdout")
        & legacy_incremental["model"].eq("covariates_plus_paired")
        & legacy_incremental["metric"].eq("delta_r2_vs_covariates")
    ].iloc[0]
    calendar_incremental = pd.read_csv(
        RESULTS / "calendar_later_incremental_model_summary.csv"
    )
    calendar_paired_incremental = calendar_incremental.loc[
        calendar_incremental["evaluation"].eq("group_holdout")
        & calendar_incremental["model"].eq("covariates_plus_paired")
        & calendar_incremental["metric"].eq("delta_r2_vs_covariates")
    ].iloc[0]
    calendar_paired_rmse = calendar_incremental.loc[
        calendar_incremental["evaluation"].eq("group_holdout")
        & calendar_incremental["model"].eq("covariates_plus_paired")
        & calendar_incremental["metric"].eq("delta_rmse_vs_covariates")
    ].iloc[0]
    comparator = pd.read_csv(
        RESULTS / "comparator_ensemble_metrics.csv"
    )
    comparator_auc = comparator.loc[
        comparator["metric"].eq("macro_auroc")
    ].set_index(["target", "mode"])
    pairwise = pd.read_csv(
        RESULTS / "comparator_pairwise_differences.csv"
    ).set_index(["target", "comparator"])
    quality = pd.read_csv(
        RESULTS / "expert_label_quality_stratified.csv"
    )
    cross_order = pd.read_csv(
        RESULTS / "cross_order_stress_ensemble_metrics.csv"
    )
    cross_order_auc = cross_order.loc[
        cross_order["metric"].eq("macro_auroc")
    ].set_index(["target", "condition"])
    cross_order_difference = pd.read_csv(
        RESULTS / "cross_order_stress_differences.csv"
    ).set_index(["target", "condition"])
    files = aggregate_files(include_internal_manifest=True)
    manifest = {
        "schema_version": 1,
        "remediation_id": "cxr-decongestion-response-remediation-20260725-v1",
        "generated_at_utc": generated_at,
        "source_commit": source_commit(),
        "files": {
            path.relative_to(REMEDIATION).as_posix(): sha256(path)
            for path in files
        },
        "summary": {
            # This is an analysis-output status, not a submission-readiness or
            # author-confirmation assertion. Those gates are tracked in the
            # separate PLOS source-compliance record.
            "status": "PASS_WITH_MATERIAL_SENSITIVITY_LIMITATIONS",
            "status_scope": "aggregate_analysis_outputs_only",
            "submission_readiness": "NOT_ASSESSED_BY_THIS_MANIFEST",
            "author_confirmation": "NOT_ASSESSED_BY_THIS_MANIFEST",
            "aggregate_files_hashed": len(files),
            "clinical_primary": {
                "cohort": "calendar_later_unambiguous",
                "n": int(
                    calendar.loc["calendar_later_adjusted_primary", "n"]
                ),
                "effect_per_0_5_score": float(
                    calendar.loc[
                        "calendar_later_adjusted_primary",
                        "effect_per_0_5_score",
                    ]
                ),
                "ci_low": float(
                    calendar.loc[
                        "calendar_later_adjusted_primary", "ci_low"
                    ]
                ),
                "ci_high": float(
                    calendar.loc[
                        "calendar_later_adjusted_primary", "ci_high"
                    ]
                ),
                "p_holm": float(
                    calendar.loc[
                        "calendar_later_adjusted_primary",
                        "p_holm_within_family",
                    ]
                ),
            },
            "complete_case": {
                "cohort": "calendar_later_unambiguous",
                "n": int(
                    calendar.loc["calendar_later_complete_case", "n"]
                ),
                "effect_per_0_5_score": float(
                    calendar.loc[
                        "calendar_later_complete_case",
                        "effect_per_0_5_score",
                    ]
                ),
                "ci_low": float(
                    calendar.loc["calendar_later_complete_case", "ci_low"]
                ),
                "ci_high": float(
                    calendar.loc["calendar_later_complete_case", "ci_high"]
                ),
            },
            "multiple_imputation": {
                "cohort": "calendar_later_unambiguous",
                "imputations": 20,
                "n": int(
                    calendar.loc[
                        "calendar_later_multiple_imputation", "n"
                    ]
                ),
                "effect_per_0_5_score": float(
                    calendar.loc[
                        "calendar_later_multiple_imputation",
                        "effect_per_0_5_score",
                    ]
                ),
                "ci_low": float(
                    calendar.loc[
                        "calendar_later_multiple_imputation", "ci_low"
                    ]
                ),
                "ci_high": float(
                    calendar.loc[
                        "calendar_later_multiple_imputation", "ci_high"
                    ]
                ),
            },
            "strict_stable_device": {
                "cohort": "calendar_later_unambiguous",
                "n": int(
                    calendar_device.loc[
                        "calendar_later_strict_stable_device", "n"
                    ]
                ),
                "effect_per_0_5_score": float(
                    calendar_device.loc[
                        "calendar_later_strict_stable_device",
                        "effect_per_0_5_score",
                    ]
                ),
                "ci_low": float(
                    calendar_device.loc[
                        "calendar_later_strict_stable_device", "ci_low"
                    ]
                ),
                "ci_high": float(
                    calendar_device.loc[
                        "calendar_later_strict_stable_device", "ci_high"
                    ]
                ),
            },
            "legacy_anchor_group_audit": {
                "status": "legacy_audit_only_not_current_primary",
                "clinical_primary": {
                    "n": int(clinical["n"]),
                    "effect_per_0_5_score": float(
                        clinical["effect_per_0_5_score"]
                    ),
                    "ci_low": float(clinical["ci_low"]),
                    "ci_high": float(clinical["ci_high"]),
                    "p_holm": float(clinical["p_holm"]),
                },
                "complete_case": {
                    "n": int(complete["n"]),
                    "effect_per_0_5_score": float(
                        complete["effect_per_0_5_score"]
                    ),
                    "ci_low": float(complete["ci_low"]),
                    "ci_high": float(complete["ci_high"]),
                },
                "multiple_imputation": {
                    "imputations": 20,
                    "n": int(imputed["n"]),
                    "effect_per_0_5_score": float(
                        imputed["effect_per_0_5_score"]
                    ),
                    "ci_low": float(imputed["ci_low"]),
                    "ci_high": float(imputed["ci_high"]),
                },
                "strict_stable_device": {
                    "n": int(strict["n"]),
                    "effect_per_0_5_score": float(
                        strict["effect_per_0_5_score"]
                    ),
                    "ci_low": float(strict["ci_low"]),
                    "ci_high": float(strict["ci_high"]),
                },
            },
            "event_component_supplement": {
                "legacy_all_output_reproduction_max_absolute_difference_ml": float(
                    event_audit[
                        "max_absolute_legacy_all_output_reproduction_difference_ml"
                    ]
                ),
                "corrected_output_decomposition_max_absolute_difference_ml": float(
                    event_audit[
                        "max_absolute_corrected_output_decomposition_difference_ml"
                    ]
                ),
                "irrigant_correction_max_absolute_difference_ml": float(
                    event_audit[
                        "max_absolute_irrigant_correction_difference_ml"
                    ]
                ),
                "official_urine_effect": float(
                    event.loc[
                        "anchor_group_later_official_urine_output",
                        "effect_per_0_5_score",
                    ]
                ),
                "official_urine_ci": [
                    float(
                        event.loc[
                            "anchor_group_later_official_urine_output",
                            "ci_low",
                        ]
                    ),
                    float(
                        event.loc[
                            "anchor_group_later_official_urine_output",
                            "ci_high",
                        ]
                    ),
                ],
                "exclude_any_rrt_or_thoracic_n": int(
                    event.loc[
                        "anchor_group_later_net_balance_exclude_any_rrt_or_thoracic",
                        "n",
                    ]
                ),
                "exclude_any_rrt_or_thoracic_effect": float(
                    event.loc[
                        "anchor_group_later_net_balance_exclude_any_rrt_or_thoracic",
                        "effect_per_0_5_score",
                    ]
                ),
            },
            "calendar_era_supplement": {
                "unambiguous_later_n": int(
                    event.loc[
                        "calendar_later_unambiguous_net_balance", "n"
                    ]
                ),
                "unambiguous_later_effect": float(
                    event.loc[
                        "calendar_later_unambiguous_net_balance",
                        "effect_per_0_5_score",
                    ]
                ),
                "boundary_crossing_pairs_filtered_analysis": int(
                    calendar_counts.loc[
                        "ambiguous_2013_2014_boundary", "n"
                    ]
                ),
            },
            "calendar_later_primary_remediation": {
                "later_n": int(
                    calendar.loc["calendar_later_adjusted_primary", "n"]
                ),
                "later_subjects": int(
                    calendar.loc[
                        "calendar_later_adjusted_primary", "subjects"
                    ]
                ),
                "adjusted_effect": float(
                    calendar.loc[
                        "calendar_later_adjusted_primary",
                        "effect_per_0_5_score",
                    ]
                ),
                "adjusted_ci": [
                    float(
                        calendar.loc[
                            "calendar_later_adjusted_primary", "ci_low"
                        ]
                    ),
                    float(
                        calendar.loc[
                            "calendar_later_adjusted_primary", "ci_high"
                        ]
                    ),
                ],
                "unadjusted_effect": float(
                    calendar.loc[
                        "calendar_later_unadjusted_primary",
                        "effect_per_0_5_score",
                    ]
                ),
                "unadjusted_ci": [
                    float(
                        calendar.loc[
                            "calendar_later_unadjusted_primary", "ci_low"
                        ]
                    ),
                    float(
                        calendar.loc[
                            "calendar_later_unadjusted_primary", "ci_high"
                        ]
                    ),
                ],
                "complete_case_n": int(
                    calendar.loc["calendar_later_complete_case", "n"]
                ),
                "complete_case_effect": float(
                    calendar.loc[
                        "calendar_later_complete_case",
                        "effect_per_0_5_score",
                    ]
                ),
                "multiple_imputation_effect": float(
                    calendar.loc[
                        "calendar_later_multiple_imputation",
                        "effect_per_0_5_score",
                    ]
                ),
                "discovery_n": int(
                    calendar.loc[
                        "calendar_discovery_adjusted_replication", "n"
                    ]
                ),
                "discovery_adjusted_effect": float(
                    calendar.loc[
                        "calendar_discovery_adjusted_replication",
                        "effect_per_0_5_score",
                    ]
                ),
                "ambiguous_n_count_only": int(
                    calendar_counts.loc[
                        "ambiguous_2013_2014_boundary", "n"
                    ]
                ),
                "patient_overlap_counts": {
                    "earlier_later": int(
                        calendar_overlap.loc[
                            ("earlier", "later"), "overlapping_patients"
                        ]
                    ),
                    "earlier_ambiguous": int(
                        calendar_overlap.loc[
                            ("earlier", "ambiguous"), "overlapping_patients"
                        ]
                    ),
                    "later_ambiguous": int(
                        calendar_overlap.loc[
                            ("later", "ambiguous"), "overlapping_patients"
                        ]
                    ),
                    "interpretation": (
                        "Pair-level strata are mutually exclusive, but patients "
                        "may contribute eligible pairs to multiple strata; the "
                        "earlier/later comparison is not patient-independent."
                    ),
                },
                "quartile_cutpoints": calendar_quartiles[
                    ["score_quartile", "lower_cutpoint", "upper_cutpoint"]
                ].to_dict(orient="records"),
                "spline_nonlinearity_p": float(
                    calendar_spline["nonlinearity_p_value"]
                ),
                "exact_official_urine_effect": float(
                    calendar.loc[
                        "calendar_later_exact_official_urine_output",
                        "effect_per_0_5_score",
                    ]
                ),
                "net_urine_only_effect": float(
                    calendar.loc[
                        "calendar_later_net_urine_only",
                        "effect_per_0_5_score",
                    ]
                ),
                "nonurine_component_effect": float(
                    calendar.loc[
                        "calendar_later_nonurine_output_component",
                        "effect_per_0_5_score",
                    ]
                ),
                "combined_exclusion_n": int(
                    calendar.loc[
                        "calendar_later_exclude_rrt_thoracic_chest_tube",
                        "n",
                    ]
                ),
                "combined_exclusion_effect": float(
                    calendar.loc[
                        "calendar_later_exclude_rrt_thoracic_chest_tube",
                        "effect_per_0_5_score",
                    ]
                ),
            },
            "calendar_later_device_sensitivity": {
                "multiplicity": (
                    "Same-estimand sensitivity; nominal p values retained and "
                    "not added to the primary multiplicity family."
                ),
                "device_labels_complete": {
                    "n": int(
                        calendar_device.loc[
                            "calendar_later_device_labels_complete", "n"
                        ]
                    ),
                    "subjects": int(
                        calendar_device.loc[
                            "calendar_later_device_labels_complete",
                            "subjects",
                        ]
                    ),
                    "effect": float(
                        calendar_device.loc[
                            "calendar_later_device_labels_complete",
                            "effect_per_0_5_score",
                        ]
                    ),
                    "ci": [
                        float(
                            calendar_device.loc[
                                "calendar_later_device_labels_complete",
                                "ci_low",
                            ]
                        ),
                        float(
                            calendar_device.loc[
                                "calendar_later_device_labels_complete",
                                "ci_high",
                            ]
                        ),
                    ],
                },
                "strict_stable_device": {
                    "definition": (
                        "Both labels observed and exactly equal; no missing-to-zero fill."
                    ),
                    "n": int(
                        calendar_device.loc[
                            "calendar_later_strict_stable_device", "n"
                        ]
                    ),
                    "subjects": int(
                        calendar_device.loc[
                            "calendar_later_strict_stable_device",
                            "subjects",
                        ]
                    ),
                    "effect": float(
                        calendar_device.loc[
                            "calendar_later_strict_stable_device",
                            "effect_per_0_5_score",
                        ]
                    ),
                    "ci": [
                        float(
                            calendar_device.loc[
                                "calendar_later_strict_stable_device",
                                "ci_low",
                            ]
                        ),
                        float(
                            calendar_device.loc[
                                "calendar_later_strict_stable_device",
                                "ci_high",
                            ]
                        ),
                    ],
                },
                "device_label_missing": {
                    "n": int(
                        calendar_device.loc[
                            "calendar_later_device_label_missing", "n"
                        ]
                    ),
                    "subjects": int(
                        calendar_device.loc[
                            "calendar_later_device_label_missing", "subjects"
                        ]
                    ),
                    "effect": float(
                        calendar_device.loc[
                            "calendar_later_device_label_missing",
                            "effect_per_0_5_score",
                        ]
                    ),
                    "ci": [
                        float(
                            calendar_device.loc[
                                "calendar_later_device_label_missing", "ci_low"
                            ]
                        ),
                        float(
                            calendar_device.loc[
                                "calendar_later_device_label_missing", "ci_high"
                            ]
                        ),
                    ],
                },
            },
            "group_holdout_incremental_performance": {
                "cohort": str(calendar_paired_incremental["cohort"]),
                "n_pairs": int(calendar_paired_incremental["n_pairs"]),
                "subjects": int(calendar_paired_incremental["subjects"]),
                "loop_equivalent_transform": "log1p",
                "splits": int(calendar_paired_incremental["n_splits"]),
                "range_type": str(calendar_paired_incremental["range_type"]),
                "paired_delta_r2_mean": float(
                    calendar_paired_incremental["mean"]
                ),
                "paired_delta_r2_split_quantile_low": float(
                    calendar_paired_incremental["empirical_q025"]
                ),
                "paired_delta_r2_split_quantile_high": float(
                    calendar_paired_incremental["empirical_q975"]
                ),
                "paired_delta_rmse_mean": float(
                    calendar_paired_rmse["mean"]
                ),
                "paired_delta_rmse_split_quantile_low": float(
                    calendar_paired_rmse["empirical_q025"]
                ),
                "paired_delta_rmse_split_quantile_high": float(
                    calendar_paired_rmse["empirical_q975"]
                ),
            },
            "legacy_anchor_group_holdout_incremental_performance": {
                "status": "legacy_audit_only_not_current_calendar_later_result",
                "cohort": "anchor_year_group_2014_2016",
                "n_pairs": 998,
                "subjects": 901,
                "loop_equivalent_transform": "raw_untransformed",
                "splits": int(legacy_paired_incremental["n_splits"]),
                "range_type": (
                    "empirical_2.5th_to_97.5th_percentile_across_10_splits_"
                    "not_confidence_interval"
                ),
                "paired_delta_r2_mean": float(
                    legacy_paired_incremental["mean"]
                ),
                "paired_delta_r2_split_quantile_low": float(
                    legacy_paired_incremental["ci_low"]
                ),
                "paired_delta_r2_split_quantile_high": float(
                    legacy_paired_incremental["ci_high"]
                ),
            },
            "expert_comparator_macro_auroc": {
                target: {
                    mode: float(comparator_auc.loc[(target, mode), "value"])
                    for mode in [
                        "paired_original",
                        "current_only",
                        "prior_only",
                        "reversed",
                        "shuffled_prior",
                        "metadata",
                    ]
                }
                for target in ["edema", "pleural_effusion"]
            },
            "retrained_reversed_information_control": {
                target: {
                    "paired_minus_reversed": float(
                        pairwise.loc[
                            (target, "reversed"),
                            "macro_auroc_difference_reference_minus_comparator",
                        ]
                    ),
                    "ci_low": float(
                        pairwise.loc[(target, "reversed"), "ci_low"]
                    ),
                    "ci_high": float(
                        pairwise.loc[(target, "reversed"), "ci_high"]
                    ),
                    "p_holm": float(
                        pairwise.loc[(target, "reversed"), "p_holm"]
                    ),
                }
                for target in ["edema", "pleural_effusion"]
            },
            "frozen_forward_cross_order_stress": {
                target: {
                    "forward_macro_auroc": float(
                        cross_order_auc.loc[
                            (target, "forward_original"), "value"
                        ]
                    ),
                    "reversed_keep_original_labels_macro_auroc": float(
                        cross_order_auc.loc[
                            (
                                target,
                                "forward_head_on_reversed_keep_labels",
                            ),
                            "value",
                        ]
                    ),
                    "reversed_invert_labels_macro_auroc": float(
                        cross_order_auc.loc[
                            (
                                target,
                                "forward_head_on_reversed_invert_labels",
                            ),
                            "value",
                        ]
                    ),
                    "forward_minus_reversed_inverted": float(
                        cross_order_difference.loc[
                            (
                                target,
                                "forward_head_on_reversed_invert_labels",
                            ),
                            "macro_auroc_reference_minus_stress",
                        ]
                    ),
                    "difference_ci_low": float(
                        cross_order_difference.loc[
                            (
                                target,
                                "forward_head_on_reversed_invert_labels",
                            ),
                            "ci_low",
                        ]
                    ),
                    "difference_ci_high": float(
                        cross_order_difference.loc[
                            (
                                target,
                                "forward_head_on_reversed_invert_labels",
                            ),
                            "ci_high",
                        ]
                    ),
                }
                for target in ["edema", "pleural_effusion"]
            },
            "expert_quality_rows": int(len(quality)),
            "claim_boundaries": [
                (
                    "The calendar-later complete-case estimate crosses the null; "
                    "device-complete and strict observed-and-stable estimates are "
                    "attenuated relative to the device-label-missing subset."
                ),
                (
                    "A retrained reversed head only shows retained information; "
                    "the frozen-forward-head stress test supports direction "
                    "sensitivity because label inversion restores performance."
                ),
                (
                    "Calendar eras are possible-year ranges; boundary-crossing "
                    "pairs remain ambiguous, and the earlier/later comparison is "
                    "not patient-independent because five patients contribute "
                    "eligible pairs to both strata."
                ),
                (
                    "Primary incremental performance uses the "
                    f"{int(calendar_paired_incremental['n_pairs']):,}-pair "
                    "calendar-unambiguous later cohort and log1p loop-equivalent "
                    "dose; the 998-pair anchor-group analysis is retained only "
                    "as a legacy audit."
                ),
                "Frozen BioViL-T pretraining used MIMIC-CXR.",
                "Observational associations are not causal treatment effects.",
            ],
        },
    }
    write_json_lf(MANIFEST, manifest)
    print(
        json.dumps(
            {
                "status": "PASS",
                "manifest": str(MANIFEST),
                "source_commit": manifest["source_commit"],
                "files": len(files),
                "manifest_sha256": sha256(MANIFEST),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
