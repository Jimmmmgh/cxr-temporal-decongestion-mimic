# Isolated remediation package (2026-07-25)

This directory contains the reproducible scientific and statistical
remediation used for the current aggregate PLOS v8 outputs. It writes derived
files only inside `remediation_20260725`.

## Scope

The staged analyses:

1. verify possible-year calendar boundaries and protected subject partitions;
2. fit missing-indicator, complete-case, multiple-imputation, device-label,
   same-view, and target-specific clinical analyses;
3. compare paired, current-only, prior-only, reversed-order, shuffled-prior,
   and metadata inputs under a common five-seed evaluation contract;
4. correct official net urine for genitourinary irrigant input and evaluate
   output components and procedure exclusions;
5. run the frozen-forward-head temporal-order stress test; and
6. evaluate subject-group-held-out incremental prediction.

Calendar strata are mutually exclusive at the eligible-pair level, but five
patients contributed eligible pairs to both the earlier and later strata. The
two adjusted estimates are therefore an era-stratified comparison, not an
independent-patient replication.

## Controlled prerequisites

Full re-execution requires independently obtained credentialed
MIMIC-CXR-JPG, MIMIC-IV, MIMIC-IV-Note, and MS-CXR-T resources, a local
MIMIC-IV database, and the restricted intermediates created by the upstream
cohort and embedding scripts in the repository root. Controlled radiographs,
reports, patient-level tables, identifiers, embeddings, predictions, and model
files are not included in this public repository.

## Stage order

From the repository root:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:MIMIC_CXR_ROOT='PATH_TO_MIMIC_CXR_JPG'
$env:PHYSIONET_DATA_ROOT='PATH_TO_OPTIONAL_LOCAL_PHYSIONET_FILES'
python remediation_20260725\scripts\extract_temporal_comparator_embeddings.py
python remediation_20260725\scripts\extract_temporal_era_mapping.py
python remediation_20260725\scripts\extract_interval_output_components.py
python remediation_20260725\scripts\run_statistical_remediation.py
python remediation_20260725\scripts\run_comparator_analysis.py
python remediation_20260725\scripts\run_cross_order_stress_test.py
python remediation_20260725\scripts\run_event_component_sensitivity.py
python remediation_20260725\scripts\run_calendar_later_remediation.py
python remediation_20260725\scripts\run_calendar_later_incremental_performance.py
python remediation_20260725\scripts\build_calendar_later_characteristics.py
python remediation_20260725\scripts\build_study_flow_counts.py
python -m pytest remediation_20260725\tests -q
python remediation_20260725\scripts\freeze_remediation_manifest.py
```

The event-component command above performs a clean credentialed database
requery. Its `--reuse-existing-components` option is only an author-side
verification path for a pre-existing restricted extraction snapshot and is
not the public clean-reproduction path.

Aggregate CSV outputs are written under `results`; public audit records and
integrity assertions are written under `qa`. The comparator embedding archive
and other row-level derivatives remain restricted.

## Interpretation boundary

Possible-year intervals do not identify a unique original calendar year.
Boundary-crossing pairs receive no era-specific inferential estimate, and the
earlier/later comparison is not fully patient-independent. BioViL-T was
pretrained on MIMIC-CXR, so the evaluation is not pretraining-independent.
Clinical associations are exploratory observational construct assessments,
not causal treatment effects or deployment evidence.
