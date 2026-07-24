# Public release boundary

## Included

- author-generated analysis and reporting code;
- SQL source queries;
- aggregate result tables;
- aggregate figure-source data;
- publication figures generated from aggregate data;
- non-patient-level audit summaries;
- reporting checklists, analysis plan, and protocol amendment.

## Excluded

- raw radiographs and radiology reports;
- direct identifiers and patient-level tables;
- image embeddings and patient-level predictions;
- model weights and optimizer state;
- database files, credentials, tokens, passwords, or access-training identifiers;
- local absolute paths, logs, process identifiers, and render caches.

The boundary is enforced by `tests/test_public_release.py`. Any CSV containing a direct MIMIC identifier column or any file with a forbidden patient-level extension causes the test to fail.
