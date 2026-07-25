# PLOS v8 aggregate source map

This map links each reported table to a public, aggregate-only source. The
descriptive `source_*.csv` files are QA/export aids and intentionally do not
reuse supporting-table numbers.

| Reported item | Aggregate source |
|---|---|
| Table 1 | `tables_plos_v8/table1_expert_performance.csv` |
| Table 2 | `tables_plos_v8/table2_clinical_characteristics.csv` |
| Table 3 | `tables_plos_v8/table3_clinical_validation.csv` |
| Table S1 | `figure_source_data_plos_v4/Fig2_expert_label_quality.csv` (`quality_stratum=all` rows contain the class counts) |
| Table S2 | `results/report_label_validation.csv` and `results/report_label_validation_by_class.csv` |
| Table S3 | `remediation_20260725/results/comparator_ensemble_metrics.csv` |
| Table S4 | `remediation_20260725/results/cross_order_stress_ensemble_metrics.csv` and `cross_order_stress_differences.csv` |
| Table S5 | `remediation_20260725/results/expert_label_quality_stratified.csv` |
| Table S6 | `remediation_20260725/results/calendar_era_inference_counts.csv`, `calendar_era_patient_overlap_counts.csv`, and `calendar_later_characteristics.csv` |
| Table S7 | `remediation_20260725/results/calendar_later_primary_remediation.csv` and `calendar_later_multiple_imputation_estimates.csv` |
| Table S8 | `remediation_20260725/results/calendar_later_primary_remediation.csv` and `calendar_later_device_sensitivity.csv` |
| Table S9 | `remediation_20260725/results/calendar_later_score_quartiles.csv` and `calendar_later_spline_test.csv` |
| Table S10 | `remediation_20260725/results/calendar_later_incremental_model_summary.csv` |
| Table S11 | `remediation_20260725/results/prespecified_clinical_outcomes.csv` |
| Table S12 | `remediation_20260725/results/calendar_later_missingness.csv` |
| Figures 1-6 | `figure_source_data_plos_v4/source_data_manifest.csv` and the listed per-figure CSV files; Fig 1 includes `Fig1B_patient_overlap.csv` |

Within the tables and figure-source manifests, a `frozen_inputs` path beginning
with `results/` is relative to `remediation_20260725/`, not to the
repository-root legacy `results/` directory.

No file in this map contains direct MIMIC identifiers, radiographs, radiology
text, clinical rows, embeddings, patient-level predictions, or model weights.
