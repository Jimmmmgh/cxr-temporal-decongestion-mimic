# Frozen statistical analysis plan

Frozen: 2026-07-22, before image-model performance inspection.

This original plan is retained unchanged as an audit artifact. The prespecified clinical gate failed. The later report-supervised redesign, stricter exclusion of all clinical subjects from model development, and exploratory interval fluid-balance analysis are documented in `PROTOCOL_AMENDMENT_20260723.md` and must not be represented as prospectively preregistered.

## Analysis populations

### Weak-label development population

Consecutive frontal MIMIC-CXR studies from the same patient, 6-168 hours apart, with matching AP/AP or PA/PA views. For each finding, uncertain labels at either time point are excluded and at least one study must be positive. Classes are improving (positive to non-positive), stable abnormal (positive to positive), and worsening (non-positive to positive). Every subject represented in the expert temporal benchmark is removed before partitioning. Development and validation are subject-disjoint using a deterministic hash.

### Expert temporal benchmark

All available MIMIC-CXR temporal expert labels for edema and pleural effusion with resolvable local JPG pairs. These subjects are never used for model or hyperparameter fitting. Label quality is retained and agreement-qualified subsets are sensitivity analyses.

### Clinical-validity population

Adults in MIMIC-IV with consecutive frontal CXRs 6-168 hours apart during one ICU stay, a positive baseline edema or pleural-effusion report label, and a completed IV furosemide or bumetanide input event after the baseline CXR and no later than the follow-up CXR. The primary analysis selects the first eligible pair per ICU stay; all eligible pairs are a clustered sensitivity analysis.

## Image models

- Encoder: frozen TorchXRayVision DenseNet121 pretrained on NIH ChestX-ray8 only.
- Primary paired representation: previous embedding, current embedding, signed difference, and absolute difference.
- Comparator 1: current-image embedding only.
- Comparator 2: acquisition metadata and interval only.
- Separate edema and pleural-effusion models.
- Hyperparameters are chosen only by subject-disjoint weak-label validation macro log loss, with macro-AUROC as a secondary selection check.

## Primary endpoint and estimand

The primary endpoint is the three-class expert progression label. The primary estimand is macro one-vs-rest AUROC of the paired model on the untouched expert benchmark, reported separately for edema and pleural effusion. The primary comparison is paired model minus current-image-only macro-AUROC.

## Secondary model metrics

One-vs-rest AUROC by class, macro average precision, balanced accuracy, multiclass log loss, Brier score, confusion matrix, and class-specific calibration. Ninety-five percent confidence intervals and paired model differences use 2,000 subject-clustered bootstrap replicates.

## Clinical-validity outcomes

The model-derived decongestion score is P(improving) minus P(worsening), fixed before clinical linkage.

Primary clinical outcome:
- urine output per kilogram during the 24 hours after the first qualifying IV loop dose, divided by IV furosemide-equivalent dose.

Secondary outcomes:
- absolute 24-hour urine output per kilogram;
- creatinine change from the latest value in the 24 hours before the first loop dose to the closest value 18-36 hours later;
- respiratory-support de-escalation by follow-up CXR;
- ICU mortality and 30-day hospital readmission as exploratory distal outcomes.

Furosemide-equivalent dose uses 1 mg IV bumetanide = 40 mg IV furosemide. Dose values outside prespecified physiologic ranges are excluded and reported.

## Statistical models

- Continuous skewed outcomes: median regression or log-linked generalized linear models with robust standard errors; unadjusted Spearman correlation is descriptive.
- Binary outcomes: logistic regression with robust standard errors.
- Adjustment set fixed a priori: age, sex, baseline edema and effusion labels, baseline creatinine, BUN, mean arterial pressure, oxygen/ventilation state, ICU type, body weight, loop-equivalent dose, time between images, and AP/PA view.
- Repeated-pair sensitivity: patient-clustered generalized estimating equations.
- Nonlinearity: restricted cubic splines for the decongestion score and loop dose.
- Missing covariates: development-only median/mode imputation with missingness indicators; complete-case analysis is a sensitivity analysis.

## Multiplicity and interpretation

Edema and pleural-effusion expert validations are co-primary and use Holm correction. Clinical urine-output efficiency is the single primary validity outcome. Remaining outcomes are secondary or exploratory and reported with false-discovery-rate adjusted q-values. Effect sizes and confidence intervals, not P values alone, determine interpretation.

## Bias and leakage checks

- Subject-disjoint partitions and subject-clustered uncertainty.
- Expert-subject exclusion from all weak-label fitting.
- Same-view primary analysis; cross-view sensitivity reported separately.
- Support-device-label stability restriction.
- Interval strata: 6-24, 24-72, and 72-168 hours.
- Baseline-label transition comparator to quantify dependence on report-derived weak labels.
- The report and all post-baseline clinical data are reference standards or outcomes, never deployable image-model predictors.
- Results are measurement-validity associations, not causal estimates of diuretic efficacy.
