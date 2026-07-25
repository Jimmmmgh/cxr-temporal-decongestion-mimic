# PLOS v8 build and QA workflow

## Public-clone scope

The public clone contains the aggregate remediation outputs, their manifest,
the aggregate table-and-figure builder, and public integrity tests. The
supported public commands are:

```powershell
python scripts/build_plos_v8_tables_figures.py --config config/plos_v8_build.json
python -m pytest remediation_20260725\tests -q
python -m pytest tests\test_public_release.py -q
```

The remainder of this document records the author-internal submission
workflow. It is intentionally not runnable from the public clone because
manuscript source files, author-only ethics confirmations, submission
templates, and portal artifacts are not published. In particular,
`audit_plos_submission.py --phase config`, DOCX generation, native Word
rendering, upload-manifest generation, release packaging, and
`tests/test_plos_v8_build_infrastructure.py` require the private author
workspace.

## Author-internal workflow

This workflow creates new v8 artifacts and never overwrites the frozen v7
package. All commands below are run from the author project root.

## 1. Freeze remediation results

Create `remediation_20260725/remediation_manifest.json` using
`config/plos_remediation_manifest.schema.json`.

Every path in `files` is relative to `remediation_20260725` and every value is
the lowercase SHA256 of that file. Patient-level files may be hash-listed for
provenance but must not be selected by the release include globs.

Validate only configuration and source policy:

```powershell
python scripts/audit_plos_submission.py --config config/plos_v8_build.json --phase config
```

## 2. Generate aggregate tables and figures

The analysis workflow writes new aggregate tables, figures, figure source data,
and their audits to the directories declared in `config/plos_v8_build.json`.
Do not reuse or overwrite the v7 directories.

Stage the six submission figures after the new figure outputs are frozen:

```powershell
python scripts/build_plos_figure_files.py --config config/plos_v8_build.json
```

## 3. Prepare reporting and ethics files

The configured CLAIM mode must be one of:

- `official_44`: map primary items 1 through 44 without gaps; or
- `reporting_map`: use an output filename containing `Reporting_Map`, not
  `Checklist`, and retain the explicit non-substitution disclaimer.

Complete the official PLOS 2026 Human Participants Research Checklist PDF.
Place it in the configured submission directory and create
`human_participants_checklist_status.json` from
`config/plos_v8_human_participants_status.template.json`. The PDF hash and
author verification are mandatory.

## 4. Build DOCX files

```powershell
node scripts/build_plos_submission_docx.js --config config/plos_v8_build.json
```

The configured build refuses to overwrite existing generated DOCX files. Its
manifest records hashes for every Markdown/CSV input and every DOCX output.

Run the submission-stage integrity gate:

```powershell
python scripts/audit_plos_submission.py --config config/plos_v8_build.json --phase submission
```

## 5. Microsoft Word native rendering

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/render_plos_docx_word.ps1 -Config config/plos_v8_build.json
```

Review every generated page PNG. Copy
`config/plos_v8_word_visual_review.template.json` to the configured visual
review path, enter the render-audit hash and every DOCX hash, and set `PASS`
only when every listed visual finding is `false`.

Run the final fail-closed gate:

```powershell
python scripts/audit_plos_submission.py --config config/plos_v8_build.json --phase final
```

## 6. Freeze the exact upload set and release

Only after the final integrity audit passes:

```powershell
python scripts/build_plos_upload_manifest.py --config config/plos_v8_build.json
python scripts/build_plos_release_package.py --config config/plos_v8_build.json
```

The upload manifest excludes the internal submission-fields worksheet by
default and lists one manuscript, S1 Appendix, cover letter, STROBE file, CLAIM
file or honest reporting map, official Human Participants Checklist, and six
TIFF figures.

## Author-internal verification

Infrastructure-only tests (not included in the public clone):

```powershell
pytest -q tests/test_plos_v8_build_infrastructure.py
```

Full project regression tests:

```powershell
pytest -q
```
