# Temporal radiographic decongestion in MIMIC

Code, aggregate results, figure-source data, and reproducibility audits for:

> Report-supervised temporal learning for radiographic decongestion: expert benchmarking and fluid-balance validation in MIMIC

## Study summary

This retrospective study used consecutive frontal chest radiographs from MIMIC-CXR-JPG and linked MIMIC-IV records. A report-supervised model compared paired radiographs and produced a decongestion score. The study evaluated:

1. discrimination of expert-labeled improving, stable, and worsening pulmonary edema and pleural effusion;
2. performance gain over a current-image-only comparator; and
3. association between the image-only temporal score and recorded net fluid balance over the exact interval between radiograph timestamps.

The repository supports inspection and re-execution by researchers who independently obtain access to the controlled MIMIC resources. It does not contain patient-level data.

## Main boundaries

- The study-specific expert and clinical subjects were excluded from downstream head fitting and model selection.
- BioViL-T was pretrained on MIMIC-CXR; evaluation is therefore not pretraining-independent.
- All data originated from one academic medical center.
- The exact fluid-balance analysis is exploratory because the prespecified urine-efficiency and respiratory-support endpoints were null.
- The stable-device restriction attenuated the fluid-balance association.
- The results do not establish causal treatment response or clinical deployment readiness.

## Repository contents

- `scripts/`: cohort construction, weak-label validation, representation extraction, model fitting, clinical validation, figures, and tables.
- `sql/`: source queries for the linked clinical variables.
- `results/`: aggregate locked result tables used in the manuscript.
- `tables/`: aggregate main and supplemental publication tables.
- `figure_source_data/`: aggregate values underlying all manuscript figures.
- `figures/`: publication-quality generated figures.
- `qa/`: aggregate, non-patient-level audit records.
- `docs/`: analysis plan, protocol amendment, reporting checklists, and public-release boundary.
- `tests/`: public-release integrity and privacy checks.

## Controlled data access

MIMIC-CXR-JPG version 2.1.0 is available through PhysioNet:

https://physionet.org/content/mimic-cxr-jpg/2.1.0/

The linked MIMIC-IV and MIMIC-IV-Note resources are available to credentialed researchers who complete the required training and accept the applicable data use agreements. The authors received no special access privileges. Other qualified researchers can apply through PhysioNet in the same manner.

The data use agreements do not permit redistribution of radiographs, reports, patient-level tables, identifiers, embeddings, predictions, or model weights. These materials are intentionally absent.

## Environment

The recorded analysis environment is listed in `environment_versions.txt`. Core Python dependencies are also summarized in `requirements.txt`. GPU-enabled PyTorch and the released BioViL-T/Health Multimodal package may require platform-specific installation.

Database credentials are read from environment variables:

- `PHYSIONET_PGPASSWORD` (preferred), or
- `PGPASSWORD`.

No credentials are stored in this repository.

## Reproduction outline

After obtaining the source databases and setting the required paths and read-only database credentials:

1. Construct report-derived progression labels with `scripts/build_report_progression_labels.py`.
2. Validate the high-precision rules with `scripts/validate_report_labeler.py`.
3. Build the image manifest and subject-disjoint pair cohorts.
4. Extract frozen BioViL-T paired representations.
5. Fit the report-supervised paired and current-image-only heads.
6. Extract the clinical cohort and exact between-radiograph fluid balance.
7. Run expert benchmarking, clinical validation, and sensitivity analyses.
8. Rebuild aggregate tables and figures.

Each stage writes an audit record and fails when frozen subject-separation or data-boundary contracts are violated. Paths and command-line options are documented in each script.

## Public verification

Run:

```bash
python -m pytest -q
```

The public tests verify that aggregate CSV files contain no direct MIMIC identifier columns, that forbidden patient-level formats are absent, and that source-data and audit assets are present.

## Licensing

- Analysis code: MIT License, see `LICENSE`.
- Aggregate tables and figure-source data: CC BY 4.0, see `DATA_LICENSE.md`.
- MIMIC source data remain governed by PhysioNet terms and are not relicensed here.

## Citation

See `CITATION.cff`. A DOI-bearing archival release is planned before article acceptance.
