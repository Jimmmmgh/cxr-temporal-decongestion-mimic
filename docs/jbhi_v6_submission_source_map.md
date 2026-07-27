# JBHI v6 aggregate source map

This map links the figures described in the IEEE Journal of Biomedical and Health Informatics v6 manuscript to public aggregate files. The repository does not contain manuscript files, portal exports, author attestations, radiographs, reports, patient-level tables, embeddings, predictions, or model weights derived from controlled MIMIC resources.

| Manuscript item | Public aggregate source |
|---|---|
| Fig. 1, analytical roles and clinical flow | `figure_source_data_plos_v4/Fig1A_analytical_roles.csv`; `Fig1B_clinical_filtering.csv`; `Fig1B_patient_overlap.csv`; `Fig1C_possible_year_rule.csv`; outcome-specific label counts in `qa/biovilt_report_clinicalholdout_model_audit.json` |
| Fig. 2, reference discrimination and temporal direction | `figure_source_data_plos_v4/Fig3_comparator_macro_auroc.csv`; `Fig4A_comparator_differences.csv`; `Fig6D_time_order_stress_metrics.csv`; `Fig6D_time_order_stress_differences.csv` |
| Fig. 3, exploratory fluid-balance association | `figure_source_data_plos_v4/Fig5A_B_calendar_later_remediation.csv`; `Fig6A_score_quartiles.csv`; `Fig6B_spline_test.csv` |
| Fig. 4, diagnostic and predictive-boundary analyses | `figure_source_data_plos_v4/Fig5A_B_calendar_later_remediation.csv`; `Fig5C_calendar_later_device_sensitivity.csv`; `Fig6C_oos_incremental_r2.csv`; `Fig6C_oos_incremental_split_metrics.csv` |
| Fig. S1, reference-label quality | `figure_source_data_plos_v4/Fig2_expert_label_quality.csv` |
| Fig. S2, input controls and seed stability | `figure_source_data_plos_v4/Fig4A_comparator_differences.csv`; `Fig4B_seed_stability.csv` |

The frozen hashes and shapes of all files in `figure_source_data_plos_v4/` are recorded in `figure_source_data_plos_v4/source_data_manifest.csv`. Aggregate table inputs and their hashes are recorded in `tables_plos_v8/tables_manifest.csv`. The analysis chronology and interpretive boundaries are documented in `docs/PROTOCOL_ADDENDUM_20260725.md` and `docs/PUBLIC_RELEASE_BOUNDARY.md`.

The JBHI submission artwork rearranges these frozen values for journal layout. It does not alter the underlying estimates.
