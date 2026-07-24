# S3 Checklist. CLAIM 2024 reporting map

Study: Report-supervised temporal learning for radiographic decongestion: expert benchmarking and fluid-balance validation in MIMIC

This manuscript-level map complements, but does not replace, any publisher-supplied CLAIM form requested during peer review.

| Reporting domain | Reported location | Status or boundary |
|---|---|---|
| Identification as a medical-imaging artificial intelligence study | Title; Abstract; Introduction | Reported |
| Clinical rationale and intended use | Introduction; Author summary; Discussion | Retrospective longitudinal phenotyping, not clinical deployment |
| Study design and data sources | Materials and methods: Study design, data sources, and reporting guidance | MIMIC-CXR-JPG version and linked-resource citations reported |
| Eligibility and pair construction | Materials and methods: Radiograph pairs; Loop-diuretic clinical cohort; S1 Appendix | Reported |
| Reference standard source and classes | Materials and methods: Radiograph pairs and expert reference standard; S1 Appendix Table S1 | Reported |
| Annotation and weak-label procedure | Materials and methods: Report-derived supervision; S1 Appendix | Reported |
| Label quality assessment | Results: Report-label performance; Fig 2; S1 Appendix Tables S2-S3 | Reported |
| Data partitions and unit of separation | Materials and methods: Radiograph pairs; Report-derived supervision | Subject-disjoint study-specific partitions |
| Dataset overlap and leakage boundary | Materials and methods: Image representation; Discussion limitations | No downstream subject overlap; encoder pretraining may include MIMIC images |
| Image preprocessing | Materials and methods: Image representation; S1 Appendix | Reported |
| Model architecture and initialization | Materials and methods: Image representation; S1 Appendix | Frozen BioViL-T encoder with shallow task-specific heads |
| Hyperparameter selection | Materials and methods: Image representation | Report-label validation log loss only |
| Comparator | Materials and methods: Image representation | Current-image-only representation |
| Calibration | Materials and methods: Image representation; S1 Appendix | Validation-only temperature scaling |
| Performance metrics and uncertainty | Materials and methods: Statistical analysis; Results; Table 1; Figs 3-4 | Subject-clustered bootstrap confidence intervals |
| Handling of repeated observations | Materials and methods: Statistical analysis | Subject-clustered bootstrap and robust standard errors |
| Handling of missing data | Materials and methods: Statistical analysis; S1 Appendix Table S9 | Numeric imputation with indicators; unknown text category; counts reported |
| Subgroup and sensitivity analyses | Materials and methods: Statistical analysis; Results; Table 3; S1 Appendix | Same view, device stability, baseline finding, interval, incremental model |
| Failure and error analysis | Results; Fig 4; Discussion | Stable-class weakness and device attenuation reported |
| Flow of observations | Fig 1; Results: Clinical cohort | Reported |
| Baseline characteristics | Table 2; S1 Appendix Table S7 | Reported |
| Main and negative results | Results; Tables 1-3; S1 Appendix Tables S4-S9 | Prespecified negative endpoints and missingness reported |
| Clinical significance and intended interpretation | Author summary; Discussion; Conclusion | Construct validity only; no causal or deployment claim |
| Generalizability | Discussion | Single-center, internal era testing only |
| Data and code access | Data availability; public GitHub repository | Aggregate data and code only; restricted artifacts excluded |
| Ethics and consent | Materials and methods: Study design, data sources, and reporting guidance | Original source approvals and secondary deidentified-data rationale reported |
| Funding and competing interests | Online submission fields | No specific funding; no competing interests declared |
| Artificial intelligence tool disclosure | Materials and methods: Use of artificial intelligence tools | Tool, uses, affected components, and author validation reported |
| Registration and protocol timing | Materials and methods: Loop-diuretic clinical cohort; Statistical Analysis Plan; Protocol Amendment | Frozen plan and dated amendment; no prospective registration claimed |

The public repository contains the executable analysis code, aggregate result tables, figure-source data, tests, and audit summaries needed to inspect the reported workflow without redistributing controlled-access patient-level data.
