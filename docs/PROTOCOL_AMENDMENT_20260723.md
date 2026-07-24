# Protocol amendment and analysis chronology

Date recorded: 2026-07-23

This document preserves the original frozen statistical analysis plan and records subsequent changes. It is an amendment and audit trail, not a claim of prospective preregistration.

## Original analysis and stop decision

The original plan used NIH ChestX-ray8 DenseNet features and CheXpert label transitions. Its primary clinical-validity endpoint was 24-hour urine-output efficiency after the first qualifying intravenous loop-diuretic dose, with respiratory-support de-escalation as a directional corroboration endpoint. The paired-image model improved only modestly on the expert benchmark, and the prespecified urine-efficiency and respiratory-support criteria were not met. Those negative results are retained in `results/clinical_associations.csv` and related audit files. They are not used as positive evidence for the final study.

## Methodological redesign

The local MIMIC-IV-Note radiology table made it possible to derive high-precision temporal supervision from explicit comparison language in reports. The rule set was frozen before a one-shot evaluation against the expert MS-CXR-T labels. Raw report text was never persisted. Rules covered 48.5% of expert edema pairs and 51.3% of expert pleural-effusion pairs, with accuracies of 96.9% and 93.4%, respectively, when covered.

The image encoder was changed to the frozen BioViL-T temporal encoder. Separate shallow heads were trained for edema and pleural-effusion change using only report-derived labels. Expert labels remained excluded from study-specific training and model selection. Temperature scaling used only the weak-label validation partition. BioViL-T itself was pretrained on MIMIC-CXR and may therefore have encountered images belonging to the expert or clinical cohorts without their study-specific labels; the benchmark is held out only from downstream head development and is neither external nor pretraining-independent.

## Strengthened leakage boundary

After identifying that the initial clinical cohort could overlap the weak-label development population, every subject represented in the clinical-validity cohort was removed from both weak-label training and hyperparameter validation. This stricter exclusion reduced the candidate weak-label pool from 61,162 to 37,975 pairs. The final model audits confirm zero subject overlap with both the expert benchmark and the clinical-validity cohort.

## Final estimands and interpretation hierarchy

The confirmatory-style primary analysis remains the originally specified expert benchmark: macro one-vs-rest AUROC for paired radiographs and the paired-minus-current-image-only AUROC difference, reported separately for pulmonary edema and pleural effusion. These expert labels were never used for downstream head fitting, calibration, or hyperparameter selection. This is described as a study-specific held-out benchmark, not as pretraining-independent evaluation.

The original urine-efficiency and respiratory-support clinical endpoints failed and are reported as negative secondary analyses. Exact fluid input and output between the two radiograph timestamps were subsequently derived from MIMIC-IV event tables. Association with interval net fluid balance was selected after feasibility work and is therefore treated as exploratory construct validation, even though results are presented separately for earlier (2008-2013) discovery and later (2014-2016) internal temporal-validation eras. It must not be described as prospectively preregistered or external validation.

The exploratory clinical estimand is the adjusted mean difference in interval net fluid balance, in mL/kg/h, per 0.5-unit higher image-derived decongestion score. In-hospital mortality, interval fluid output, urine output, creatinine change, and respiratory-support de-escalation are secondary or exploratory outcomes. All clinical estimates are observational associations and do not estimate a causal effect of loop diuretics.

## Added robustness analyses

Robustness analyses added after the redesign include exclusion of all clinical subjects from model development, a current-image-only comparator, incremental adjustment for the current-image-only score, same-view restriction, stable support-device-label restriction, training restricted to weak pairs with stable support-device labels, finding-specific subgroups, and a 12-120-hour radiograph interval restriction. Attenuation in the stable-device validation subset is disclosed and limits claims about complete removal of device-related shortcut information.

## Final claim boundary

The final study supports an image-inference temporal response marker with expert benchmark validity and exploratory clinical construct validity in one deidentified US academic-center dataset. It does not establish external transportability, causal treatment response, prospective utility, or clinical deployment readiness.
