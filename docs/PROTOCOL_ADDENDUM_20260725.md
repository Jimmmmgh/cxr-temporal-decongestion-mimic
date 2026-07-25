# Protocol and analysis addendum

Date: 25 July 2026

This addendum preserves the analysis chronology and supersedes conflicting
methodological wording in `PROTOCOL_AMENDMENT_20260723.md`. It does not convert
the post hoc analyses into prospectively specified outcomes.

## Calendar-period reconstruction

MIMIC deidentification provides shifted event dates, `anchor_year`, and a
three-year `anchor_year_group`; it does not reveal one exact original event
year. Each image pair was therefore assigned a possible original-year
interval. A pair was classified as earlier only when its latest possible year
was 2013 or earlier, and later only when its earliest possible year was 2014
or later. Pairs whose interval crossed the 2013/2014 boundary were counted but
excluded from era-specific inference. The earlier document's exact
“2008-2013” and “2014-2016” labels are superseded.

The calendar assignments were mutually exclusive at the eligible-pair level,
not necessarily at the patient level. Five patients contributed eligible pairs
to both the earlier and later strata, 21 to both the earlier and
boundary-crossing strata, and 24 to both the later and boundary-crossing
strata. The earlier adjusted estimate is therefore an era-stratified
comparison, not an independent-patient replication. Standard errors within
each inferential stratum were clustered by patient.

## Evaluation exposure

The reference-standard benchmark was excluded from study-specific head fitting
and selection, but it was inspected during statistical audit, method
remediation, and manuscript redesign. It is developmental held-out testing,
not a one-shot independent confirmatory evaluation. BioViL-T was pretrained on
MIMIC-CXR, so the evaluation is also not pretraining-independent.

## Post hoc outcome boundary

The original urine-efficiency primary endpoint did not meet its prespecified
gate. Exact between-radiograph fluid balance was derived subsequently and is a
post hoc exploratory construct assessment, not prospective clinical
validation, causal treatment-response estimation, or deployment evidence. All
prespecified secondary and distal clinical outcomes are retained in the
supplement, including statistically associated results that were not promoted
after the primary gate failed.

## Corrected output construction

The official MIMIC-IV net-urine definition subtracts genitourinary irrigant
input. Corrected total output was defined as official net urine plus nonurine
output, and corrected net balance as interval input minus corrected total
output. Event-level re-extraction also identified active renal-replacement
therapy, positive thoracic-drain output, and chest-tube placement. After this
correction and the frozen plausibility filters, the clinical cohort contained
2,674 pairs from 2,378 patients; the calendar-unambiguous later analysis
contained 1,422 pairs from 1,280 patients.

## Protocol deviations and traceability

The archived clinical analysis estimated in-hospital death, whereas the
original plan used the wording “ICU mortality”; these definitions are not
treated as interchangeable. The archived q values for secondary and
exploratory clinical outcomes came from a global Benjamini-Hochberg family
across all modeled outcome-by-subset combinations, rather than a family
restricted to the five nonprimary outcomes displayed in Table S11. They are
therefore labeled as archived broader-family q values; the urine-efficiency
primary gate used its nominal P value. The frozen remediation manifest records hashes of
the aggregate analysis outputs and the exact public code commit used for the
final build. Controlled radiographs, reports, clinical rows, identifiers,
embeddings, predictions, and model files are not redistributed.
