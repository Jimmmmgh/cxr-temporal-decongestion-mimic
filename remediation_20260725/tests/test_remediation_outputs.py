"""Integrity tests for the independent remediation outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
QA = ROOT / "qa"


def read_json(name: str) -> object:
    return json.loads((QA / name).read_text(encoding="utf-8"))


def test_required_outputs_exist() -> None:
    required = [
        RESULTS / "clinical_robustness_associations.csv",
        RESULTS / "multiple_imputation_estimates.csv",
        RESULTS / "strict_device_subset_counts.csv",
        RESULTS / "incremental_model_performance.csv",
        RESULTS / "incremental_model_summary.csv",
        RESULTS / "calendar_later_incremental_model_performance.csv",
        RESULTS / "calendar_later_incremental_model_summary.csv",
        RESULTS / "expert_label_quality_stratified.csv",
        RESULTS / "comparator_seed_metrics.csv",
        RESULTS / "comparator_seed_summary.csv",
        RESULTS / "comparator_ensemble_metrics.csv",
        RESULTS / "comparator_pairwise_differences.csv",
        RESULTS / "output_procedure_feasibility.csv",
        RESULTS / "event_component_calendar_counts.csv",
        RESULTS / "event_component_calendar_sensitivity.csv",
        RESULTS / "calendar_later_primary_remediation.csv",
        RESULTS / "calendar_later_score_quartiles.csv",
        RESULTS / "calendar_later_spline_test.csv",
        RESULTS / "calendar_later_multiple_imputation_estimates.csv",
        RESULTS / "calendar_era_inference_counts.csv",
        RESULTS / "calendar_era_patient_overlap_counts.csv",
        RESULTS / "calendar_later_device_sensitivity.csv",
        RESULTS / "calendar_later_characteristics.csv",
        RESULTS / "study_flow_counts.csv",
        RESULTS / "cross_order_stress_seed_metrics.csv",
        RESULTS / "cross_order_stress_ensemble_metrics.csv",
        RESULTS / "cross_order_stress_differences.csv",
        RESULTS / "prespecified_clinical_outcomes.csv",
        RESULTS / "calendar_later_missingness.csv",
        QA / "anchor_year_identifiability_audit.json",
        QA / "source_field_availability.json",
        QA / "interval_output_component_extraction_audit.json",
        QA / "temporal_era_mapping_audit.json",
        QA / "event_component_calendar_sensitivity_audit.json",
        QA / "calendar_later_remediation_audit.json",
        QA / "calendar_later_incremental_model_audit.json",
        QA / "calendar_later_characteristics_audit.json",
        QA / "study_flow_counts_audit.json",
        QA / "cross_order_stress_audit.json",
        QA / "cross_order_stress_assertions.json",
        QA / "temporal_comparator_embedding_audit.json",
        QA / "comparator_analysis_audit.json",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in required)


def test_clinical_robustness_counts_and_boundaries() -> None:
    frame = pd.read_csv(RESULTS / "clinical_robustness_associations.csv").set_index(
        "analysis"
    )
    assert int(frame.loc["overall_missing_indicator", "n"]) == 998
    assert int(frame.loc["overall_complete_case", "n"]) == 273
    assert int(frame.loc["multiple_imputation_pooled", "n"]) == 998
    assert int(frame.loc["device_labels_complete", "n"]) == 524
    assert int(frame.loc["strict_stable_device", "n"]) == 495
    assert frame.loc["overall_missing_indicator", "ci_high"] < 0
    assert frame.loc["multiple_imputation_pooled", "ci_high"] < 0
    assert (
        frame.loc["overall_complete_case", "ci_low"]
        < 0
        < frame.loc["overall_complete_case", "ci_high"]
    )
    assert (
        frame.loc["strict_stable_device", "ci_low"]
        < 0
        < frame.loc["strict_stable_device", "ci_high"]
    )
    assert frame.loc["edema_present_target_specific", "ci_high"] < 0
    assert frame.loc["effusion_present_target_specific", "ci_high"] < 0
    assert frame[["p_holm", "p_fdr_bh"]].ge(0).all(axis=None)
    assert frame[["p_holm", "p_fdr_bh"]].le(1).all(axis=None)


def test_multiple_imputation_is_complete_and_finite() -> None:
    frame = pd.read_csv(RESULTS / "multiple_imputation_estimates.csv")
    assert len(frame) == 20
    assert frame["imputation"].nunique() == 20
    assert frame["n"].eq(998).all()
    assert np.isfinite(
        frame[
            ["effect_per_0_5_score", "within_variance", "standard_error"]
        ].to_numpy()
    ).all()


def test_group_holdout_has_no_subject_leakage() -> None:
    frame = pd.read_csv(RESULTS / "incremental_model_performance.csv")
    holdout = frame.loc[frame["evaluation"].eq("group_holdout")]
    assert len(holdout) == 40
    assert holdout["subject_overlap"].fillna(0).eq(0).all()
    assert holdout["seed"].nunique() == 10


def test_calendar_later_group_holdout_contract_and_ranges() -> None:
    frame = pd.read_csv(
        RESULTS / "calendar_later_incremental_model_performance.csv"
    )
    summary = pd.read_csv(
        RESULTS / "calendar_later_incremental_model_summary.csv"
    )
    assert len(frame) == 40
    assert frame["cohort"].eq("calendar_later_unambiguous").all()
    assert frame["cohort_n_pairs"].eq(1422).all()
    assert frame["cohort_subjects"].eq(1280).all()
    assert frame["subject_overlap"].eq(0).all()
    assert frame["seed"].nunique() == 10
    assert frame.groupby("split")["model"].nunique().eq(4).all()
    assert (frame["n_train"] + frame["n_test"]).eq(1422).all()
    assert (frame["train_subjects"] + frame["test_subjects"]).eq(1280).all()
    assert frame["loop_dose_transform"].eq("log1p").all()
    assert {
        "empirical_q025",
        "empirical_q975",
        "range_type",
    }.issubset(summary.columns)
    assert not {"ci_low", "ci_high"}.intersection(summary.columns)
    assert summary["range_type"].str.endswith(
        "not_confidence_interval"
    ).all()
    paired = summary.loc[
        summary["model"].eq("covariates_plus_paired")
        & summary["metric"].eq("delta_r2_vs_covariates")
    ].iloc[0]
    assert int(paired["n_pairs"]) == 1422
    assert int(paired["subjects"]) == 1280
    assert int(paired["n_splits"]) == 10
    audit = read_json("calendar_later_incremental_model_audit.json")
    assert audit["status"] == "PASS"
    for check in [
        "cohort_n_pairs_is_1422",
        "cohort_subjects_is_1280",
        "all_split_subject_overlaps_zero",
        "all_split_rows_partition_full_cohort",
        "all_split_subjects_partition_full_cohort",
        "raw_loop_dose_excluded_from_model_features",
        "log1p_loop_dose_in_model_features",
        "log1p_values_exact",
        "summary_uses_empirical_ranges_not_ci",
    ]:
        assert audit["checks"][check] is True


def test_expert_quality_has_clustered_confidence_intervals() -> None:
    frame = pd.read_csv(RESULTS / "expert_label_quality_stratified.csv")
    expected = {
        ("edema", "all"),
        ("edema", "one_expert"),
        ("pleural_effusion", "all"),
        ("pleural_effusion", "multiple_experts"),
        ("pleural_effusion", "disagreement"),
        ("pleural_effusion", "one_expert"),
    }
    assert set(zip(frame["target"], frame["quality_stratum"])) == expected
    assert frame["bootstrap_unit"].eq("subject").all()
    assert frame["bootstrap_replicates"].ge(1900).all()
    assert (
        frame["macro_auroc_difference_ci_low"]
        < frame["macro_auroc_difference"]
    ).all()
    assert (
        frame["macro_auroc_difference"]
        < frame["macro_auroc_difference_ci_high"]
    ).all()


def test_comparators_cover_modes_seeds_and_negative_controls() -> None:
    seed = pd.read_csv(RESULTS / "comparator_seed_metrics.csv")
    modes = {
        "paired_original",
        "current_only",
        "prior_only",
        "reversed",
        "shuffled_prior",
        "metadata",
    }
    assert set(seed["mode"]) == modes
    assert set(seed["target"]) == {"edema", "pleural_effusion"}
    assert (
        seed.groupby(["target", "mode", "metric"])["seed"].nunique().eq(5).all()
    )
    pairwise = pd.read_csv(RESULTS / "comparator_pairwise_differences.csv")
    assert len(pairwise) == 10
    reversed_rows = pairwise.loc[pairwise["comparator"].eq("reversed")]
    assert (reversed_rows["ci_low"] < 0).all()
    assert (reversed_rows["ci_high"] > 0).all()
    shuffled_rows = pairwise.loc[pairwise["comparator"].eq("shuffled_prior")]
    assert (shuffled_rows["ci_low"] > 0).all()
    assert pairwise[["p_holm", "p_fdr_bh"]].ge(0).all(axis=None)
    assert pairwise[["p_holm", "p_fdr_bh"]].le(1).all(axis=None)


def test_temporal_and_event_field_boundaries_are_explicit() -> None:
    anchor = read_json("anchor_year_identifiability_audit.json")
    assert anchor["exact_anchor_year_available"] is False
    assert anchor["exact_real_calendar_year_reconstructible"] is False
    assert anchor["subjects_with_more_than_one_anchor_group"] == 0
    assert anchor["supplemental_anchor_year_mapping_available"] is True
    fields = read_json("source_field_availability.json")
    assert fields["exact_interval_total_output_available"] is True
    assert fields["event_level_output_itemid_available_in_restricted_data"] is False
    assert fields["status"] == "PREEXISTING_RESTRICTED_SNAPSHOT_ONLY"
    assert fields["supplemental_database_requery_available"] is True


def test_source_field_audit_accepts_standard_mimic_iv_root(
    monkeypatch, tmp_path: Path
) -> None:
    from remediation_20260725.scripts import run_statistical_remediation

    mimic_root = tmp_path / "mimiciv"
    (mimic_root / "icu").mkdir(parents=True)
    (mimic_root / "hosp").mkdir()
    (mimic_root / "icu" / "outputevents.csv.gz").touch()
    (mimic_root / "hosp" / "patients.csv.gz").touch()
    (mimic_root / "icu" / "chartevents.csv.gz").touch()

    outside_root = tmp_path / "outside"
    outside_root.mkdir()
    (outside_root / "procedureevents.csv.gz").touch()

    monkeypatch.delenv("PHYSIONET_DATA_ROOT", raising=False)
    monkeypatch.setenv("MIMIC_IV_ROOT", str(mimic_root))
    audit, _ = run_statistical_remediation.source_field_audit(pd.DataFrame())

    assert audit["local_event_file_scan_status"] == "COMPLETE"
    assert audit["local_event_level_files_found"] == [
        "hosp/patients.csv.gz",
        "icu/outputevents.csv.gz",
    ]


def test_event_component_and_calendar_sensitivities() -> None:
    frame = pd.read_csv(
        RESULTS / "event_component_calendar_sensitivity.csv"
    ).set_index("analysis")
    urine = frame.loc["anchor_group_later_official_urine_output"]
    nonurine = frame.loc["anchor_group_later_nonurine_output"]
    excluded = frame.loc[
        "anchor_group_later_net_balance_exclude_any_rrt_or_thoracic"
    ]
    calendar = frame.loc["calendar_later_unambiguous_net_balance"]
    assert int(urine["n"]) == 998
    assert urine["ci_low"] > 0
    assert nonurine["ci_low"] < 0 < nonurine["ci_high"]
    assert int(excluded["n"]) == 851
    assert excluded["ci_high"] < 0
    assert int(calendar["n"]) == 1422
    assert calendar["ci_high"] < 0
    extraction = read_json("interval_output_component_extraction_audit.json")
    assert extraction["max_absolute_reproduction_difference_ml"] == 0
    assert extraction["max_absolute_corrected_decomposition_difference_ml"] == 0
    assert (
        extraction["max_absolute_irrigant_correction_identity_difference_ml"]
        == 0
    )
    assert extraction["irrigant_impact"]["corrected_plausible_pairs"] == 2674
    assert extraction["rrt_active_pairs"] > 0
    assert extraction["thoracic_drain_positive_pairs"] > 0
    sensitivity = read_json("event_component_calendar_sensitivity_audit.json")
    assert sensitivity["status"] == "PASS"


def test_calendar_later_primary_quartiles_spline_and_missingness() -> None:
    frame = pd.read_csv(
        RESULTS / "calendar_later_primary_remediation.csv"
    ).set_index("analysis")
    assert int(frame.loc["calendar_later_adjusted_primary", "n"]) == 1422
    assert int(frame.loc["calendar_discovery_adjusted_replication", "n"]) == 710
    assert int(frame.loc["calendar_later_complete_case", "n"]) == 375
    assert int(frame.loc["calendar_later_multiple_imputation", "n"]) == 1422
    assert "calendar_later_nonurine_output_component" in frame.index
    assert "calendar_later_nonurine_output_control" not in frame.index
    assert frame.loc["calendar_later_adjusted_primary", "ci_high"] < 0
    assert (
        frame.loc["calendar_later_complete_case", "ci_low"]
        < 0
        < frame.loc["calendar_later_complete_case", "ci_high"]
    )
    assert frame.loc["calendar_later_multiple_imputation", "ci_high"] < 0
    assert not any("ambiguous" in value for value in frame.index)
    counts = pd.read_csv(RESULTS / "calendar_era_inference_counts.csv").set_index(
        "calendar_era"
    )
    assert int(counts.loc["ambiguous_2013_2014_boundary", "n"]) == 542
    assert (
        counts.loc[
            "ambiguous_2013_2014_boundary", "inferential_use"
        ]
        == "count_only_no_inference"
    )
    quartiles = pd.read_csv(RESULTS / "calendar_later_score_quartiles.csv")
    assert quartiles["n"].sum() == 1422
    assert quartiles["net_balance_median"].is_monotonic_decreasing
    spline = pd.read_csv(RESULTS / "calendar_later_spline_test.csv").iloc[0]
    assert spline["nonlinearity_p_value"] > 0.05
    assert spline["overall_score_p_value"] < 0.001
    audit = read_json("calendar_later_remediation_audit.json")
    assert audit["status"] == "PASS"


def test_calendar_era_patient_overlap_is_explicit_and_exact() -> None:
    frame = pd.read_csv(
        RESULTS / "calendar_era_patient_overlap_counts.csv"
    ).set_index(["stratum_a", "stratum_b"])
    observed = frame["overlapping_patients"].astype(int).to_dict()
    assert observed == {
        ("earlier", "later"): 5,
        ("earlier", "ambiguous"): 21,
        ("later", "ambiguous"): 24,
    }
    assert frame.loc[
        ("earlier", "later"), "interpretation"
    ].startswith("Pair assignments are mutually exclusive")


def test_frozen_manifest_carries_patient_overlap_boundary() -> None:
    manifest = json.loads(
        (ROOT / "remediation_manifest.json").read_text(encoding="utf-8")
    )
    overlap = manifest["summary"]["calendar_later_primary_remediation"][
        "patient_overlap_counts"
    ]
    assert overlap["earlier_later"] == 5
    assert overlap["earlier_ambiguous"] == 21
    assert overlap["later_ambiguous"] == 24
    assert "not patient-independent" in overlap["interpretation"]


def test_calendar_later_device_sensitivity_uses_strict_observed_labels() -> None:
    frame = pd.read_csv(
        RESULTS / "calendar_later_device_sensitivity.csv"
    ).set_index("analysis")
    complete = frame.loc["calendar_later_device_labels_complete"]
    strict = frame.loc["calendar_later_strict_stable_device"]
    missing = frame.loc["calendar_later_device_label_missing"]
    assert int(complete["n"]) == 728
    assert int(strict["n"]) == 685
    assert int(missing["n"]) == 694
    assert int(complete["n"]) + int(missing["n"]) == 1422
    assert int(strict["n"]) <= int(complete["n"])
    assert strict["ci_high"] < 0
    assert missing["ci_high"] < 0
    assert "never filled" in strict["device_subset_definition"]
    audit = read_json("calendar_later_remediation_audit.json")
    for check in [
        "device_complete_plus_missing_equals_later",
        "strict_stable_is_subset_of_device_complete",
        "strict_stable_has_no_missing_device_labels",
        "strict_stable_uses_exact_observed_equality",
    ]:
        assert audit["checks"][check] is True


def test_forward_head_cross_order_stress_behaves_directionally() -> None:
    frame = pd.read_csv(
        RESULTS / "cross_order_stress_ensemble_metrics.csv"
    )
    auc = frame.loc[frame["metric"].eq("macro_auroc")].set_index(
        ["target", "condition"]
    )
    for target in ["edema", "pleural_effusion"]:
        forward = auc.loc[(target, "forward_original"), "value"]
        reversed_keep = auc.loc[
            (target, "forward_head_on_reversed_keep_labels"), "value"
        ]
        reversed_invert = auc.loc[
            (target, "forward_head_on_reversed_invert_labels"), "value"
        ]
        shuffled = auc.loc[
            (target, "forward_head_on_shuffled_prior"), "value"
        ]
        assert forward > 0.75
        assert reversed_keep < 0.40
        assert reversed_invert > 0.74
        assert shuffled < forward
    assert read_json("cross_order_stress_assertions.json")["status"] == "PASS"


def test_prespecified_clinical_outcomes_are_traceable() -> None:
    frame = pd.read_csv(RESULTS / "prespecified_clinical_outcomes.csv")
    assert set(frame["endpoint"]) == {
        "urine_efficiency_ml_kg_mg",
        "urine_output_24h_ml_kg",
        "creatinine_change",
        "respiratory_deescalation",
        "hospital_expire_flag",
        "readmission_30d",
    }
    non_creatinine = frame.loc[~frame["endpoint"].eq("creatinine_change")]
    assert non_creatinine["n"].eq(2655).all()
    assert non_creatinine["subjects"].eq(2360).all()
    creatinine = frame.set_index("endpoint").loc["creatinine_change"]
    assert int(creatinine["n"]) == 2098
    assert int(creatinine["subjects"]) == 1895
    assert creatinine["ci_low"] < 0 < creatinine["ci_high"]
    primary = frame.set_index("endpoint").loc["urine_efficiency_ml_kg_mg"]
    respiratory = frame.set_index("endpoint").loc["respiratory_deescalation"]
    assert primary["ci_low"] < 1 < primary["ci_high"]
    assert respiratory["ci_low"] < 1 < respiratory["ci_high"]
    assert np.isclose(respiratory["p_fdr_q"], 0.7016145587019754)
    assert frame["source_file"].eq(
        "results/clinical_associations_biovilt_report.csv"
    ).all()
    assert frame["source_row"].tolist() == list(range(9, 15))


def test_calendar_later_missingness_matches_supplement() -> None:
    frame = pd.read_csv(RESULTS / "calendar_later_missingness.csv").set_index(
        "variable"
    )
    assert len(frame) == 11
    assert frame["denominator_n"].eq(1422).all()
    assert int(
        frame.loc["baseline_pulmonary_edema_structured_label", "missing_n"]
    ) == 431
    assert int(
        frame.loc["followup_support_device_structured_label", "missing_n"]
    ) == 478
    assert int(frame.loc["creatinine_change", "missing_n"]) == 287
    expected = (100 * frame["missing_n"] / frame["denominator_n"]).round(1)
    assert np.allclose(expected, frame["missing_percent"])


def test_aggregate_results_do_not_export_row_level_identifiers() -> None:
    forbidden = {
        "subject_id",
        "stay_id",
        "hadm_id",
        "study_id",
        "dicom_id",
        "previous_dicom_id",
        "image_relative_path",
    }
    for path in RESULTS.glob("*.csv"):
        columns = set(pd.read_csv(path, nrows=1).columns)
        assert not (columns & forbidden), f"{path.name}: {columns & forbidden}"


def test_internal_assertion_files_pass() -> None:
    assert read_json("validation_assertions.json")["status"] == "PASS"
    assert read_json("comparator_validation_assertions.json")["status"] == "PASS"
