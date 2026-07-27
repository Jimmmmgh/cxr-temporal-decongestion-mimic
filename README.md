# Temporal chest-radiograph change and fluid-balance association in MIMIC

Code, aggregate results, figure-source data, and reproducibility audits for:

> Report-Supervised Temporal Chest Radiograph Modeling for Decongestion Assessment and Fluid-Balance Association

## Current study version

This branch contains the corrected aggregate analysis supporting the IEEE Journal of Biomedical and Health Informatics v6 submission package. The study used consecutive frontal chest radiographs from MIMIC-CXR-JPG and linked MIMIC-IV records to evaluate a report-supervised paired-image score for improving, stable, or worsening pulmonary edema and pleural effusion. Manuscript files, author attestations, portal records, and controlled patient-level data are intentionally excluded from this public repository.

The current clinical cohort contains 2,674 radiograph pairs. Because MIMIC dates are deidentified, calendar strata are based on possible-year intervals derived from anchor information, not reconstructed exact calendar years. The primary exploratory clinical analysis uses 1,422 pairs that are unambiguously in the later possible-year period. Pair assignments were mutually exclusive, but five patients contributed eligible pairs to both the earlier and later strata; the two adjusted estimates are therefore an era-stratified comparison, not an independent-patient replication. The output extraction corrects genitourinary irrigant accounting. These definitions supersede older aggregate outputs in the repository history.

The study evaluates:

1. temporal discrimination against held-out, report-informed, radiologist-reviewed reference labels;
2. paired-image performance relative to current-image-only, shuffled-prior, metadata, and temporal-order controls; and
3. an exploratory association between the frozen image score and recorded net fluid balance over the exact between-radiograph interval.

This was not a one-shot training experiment. Developmental held-out data were used during study-specific model development, while the reported reference-standard cohort remained excluded from fitting. BioViL-T was pretrained on MIMIC-CXR, so the evaluation is not pretraining-independent.

## Interpretation boundaries

- The clinical fluid-balance analysis is post hoc and is reported as exploratory construct assessment, not causal validation.
- The prespecified urine-efficiency primary endpoint did not meet its analysis gate.
- The complete-case confidence interval for the later-period fluid-balance association included zero.
- Out-of-sample incremental prediction beyond clinical covariates was limited.
- All data originated from one academic medical center.
- The results do not establish treatment response, causal benefit, clinical validity, or deployment readiness.

## Repository map

- `remediation_20260725/`: current frozen aggregate analysis scripts, aggregate results, audit records, and tests.
- `tables_plos_v8/`: stable historical path containing current aggregate tables and source tables.
- `figure_source_data_plos_v4/`: stable historical path containing current aggregate values underlying the JBHI figures.
- `figures_plos_v4/`: audit-trace figure exports in PNG, TIFF, and PDF formats.
- `scripts/`: cohort construction, model analysis, aggregate build, and audit entry points.
- `sql/`: source queries for linked clinical variables.
- `qa/`: public-release privacy and reproducibility audits.
- `docs/`: protocol amendment/addendum, reporting maps, public-release boundary, and aggregate source map.
- `tests/`: public integrity, privacy, and build-contract tests.

The current JBHI figure-to-source mapping is documented in `docs/jbhi_v6_submission_source_map.md`; the earlier aggregate build mapping remains in `docs/plos_v8_aggregate_source_map.md` for path-level traceability.

Within `tables_plos_v8/tables_manifest.csv` and
`figure_source_data_plos_v4/source_data_manifest.csv`, each `frozen_inputs`
entry beginning with `results/` is relative to `remediation_20260725/`.
The repository-root `results/` directory contains legacy aggregate artifacts
retained for historical traceability and is not the source of the current
frozen tables or figures.

## Controlled data access

MIMIC-CXR-JPG version 2.1.0 is available through PhysioNet:

https://physionet.org/content/mimic-cxr-jpg/2.1.0/

The linked MIMIC-IV and MIMIC-IV-Note resources are available to credentialed researchers who complete the required training and accept the applicable data use agreements. The authors received no special access privileges. Other qualified researchers can apply through PhysioNet in the same manner.

The data use agreements do not permit redistribution of radiographs, reports, patient-level tables, identifiers, embeddings, predictions, or model weights. This repository therefore contains only code, aggregate tables, aggregate figure-source data, and non-patient-level audit records.

## Reproduction

The recorded environment is listed in `environment_versions.txt`; core Python dependencies are summarized in `requirements.txt`. Database credentials are read from `PHYSIONET_PGPASSWORD` or `PGPASSWORD` and are not stored here.

For aggregate verification:

```bash
python -m pytest -q
python -m pytest remediation_20260725/tests/test_remediation_outputs.py -q
```

To rebuild the current aggregate tables and figures after the frozen remediation manifest is available:

```bash
python scripts/build_plos_v8_tables_figures.py --config config/plos_v8_build.json
```

The public repository supports this frozen aggregate build. Historical `plos_v8`
and `plos_v4` directory names are retained so recorded hashes and tests remain
reproducible; they do not identify the current target journal. Controlled
manuscript source files, author-only confirmations, and portal artifacts are not
published here and are not required by the aggregate table-and-figure command.

Full re-execution starts with independently obtained controlled MIMIC resources, uses the cohort and representation scripts in `scripts/`, and then runs the staged analyses in `remediation_20260725/scripts/`. Each stage writes an audit record and checks frozen cohort, subject-separation, and data-boundary contracts. Exact stage order, controlled prerequisites, and the distinction between database requery and the author-only restricted-snapshot reuse option are documented in `remediation_20260725/README.md`.

## Licensing

- Analysis code: MIT License, see `LICENSE`.
- Aggregate tables and figure-source data: CC BY 4.0, see `DATA_LICENSE.md`.
- MIMIC source data remain governed by PhysioNet terms and are not relicensed here.

## Citation

See `CITATION.cff`. A DOI-bearing archival release is planned before article acceptance.
