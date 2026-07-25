# PLOS v8 figure rebuild report

Date: 25 July 2026

## Scope

All six main figures were rebuilt from aggregate outputs frozen by
`remediation_20260725/remediation_manifest.json`. The redraw uses no
patient-level records, radiograph pixels, report text, identifiers, embeddings,
predictions, or model weights.

## Current figure set

- **Fig 1:** downstream analytical roles, clinical-cohort filtering, and the
  possible-year calendar rule. Calendar groups are mutually exclusive at the
  pair level; five patients contributed eligible pairs to both the earlier and
  later strata, so the adjusted estimates are not patient-independent.
- **Fig 2:** reference-standard performance by released label-quality stratum,
  using the frozen seed-20260722 heads as a sensitivity analysis distinct from
  the five-seed ensemble.
- **Fig 3:** five-seed ensemble macro-AUROC and paired-minus-current-image
  differences with patient-clustered bootstrap intervals.
- **Fig 4:** comparator differences and observed five-seed ranges. No confusion
  matrix or calibration panel is included in the current main figure set.
- **Fig 5:** later-period primary association, earlier adjusted comparison,
  missing-data analyses, procedure exclusion, endpoint components, and
  device-label sensitivities.
- **Fig 6:** score quartiles, spline tests, subject-group-held-out incremental
  performance, and the frozen-forward-head temporal-order stress test.

## Technical contract

- Six double-column figures are generated in PNG, RGB LZW TIFF, and vector PDF.
- TIFF upload files are audited for 600 dpi resolution and the journal size
  limit.
- Every plotted value has an aggregate CSV in
  `figure_source_data_plos_v4/`; its frozen input is recorded in
  `source_data_manifest.csv`.
- The figures and a contact sheet are visually reviewed for clipping,
  overlap, legibility, and semantic consistency after each final rebuild.
- The current build entry point is
  `scripts/build_plos_v8_tables_figures.py` with
  `config/plos_v8_build.json`.
