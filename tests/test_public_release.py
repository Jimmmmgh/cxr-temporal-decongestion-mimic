from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIRECT_IDENTIFIERS = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "study_id",
    "dicom_id",
    "note_id",
}
FORBIDDEN_SUFFIXES = {
    ".dcm",
    ".jpg",
    ".jpeg",
    ".parquet",
    ".npz",
    ".npy",
    ".pt",
    ".pth",
    ".safetensors",
    ".log",
    ".pid",
}
TEXT_SUFFIXES = {".md", ".py", ".sql", ".js", ".json", ".csv", ".tsv", ".txt", ".cff", ""}
ABSOLUTE_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\")
STATIC_SECRET = re.compile(
    r"(?i)(?:password|passwd|api[_-]?key|secret|access[_-]?token)"
    r"\s*[:=]\s*['\"][^'\"]{4,}['\"]"
)


def public_files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.parts and "__pycache__" not in path.parts
    ]


def test_forbidden_patient_level_formats_are_absent():
    forbidden = [
        path.relative_to(ROOT).as_posix()
        for path in public_files()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES
    ]
    assert forbidden == []


def test_aggregate_csv_files_have_no_direct_identifier_columns():
    findings = []
    for path in public_files():
        if path.suffix.lower() != ".csv":
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        matched = sorted(DIRECT_IDENTIFIERS.intersection(header))
        if matched:
            findings.append((path.relative_to(ROOT).as_posix(), matched))
    assert findings == []


def test_text_files_have_no_absolute_local_paths_or_static_secrets():
    paths = []
    secrets = []
    for path in public_files():
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        relative = path.relative_to(ROOT).as_posix()
        if ABSOLUTE_WINDOWS_PATH.search(text):
            paths.append(relative)
        if STATIC_SECRET.search(text):
            secrets.append(relative)
    assert paths == []
    assert secrets == []


def test_required_public_assets_exist():
    required = [
        ROOT / "README.md",
        ROOT / "LICENSE",
        ROOT / "DATA_LICENSE.md",
        ROOT / "CITATION.cff",
        ROOT / "scripts" / "train_biovilt_models.py",
        ROOT / "scripts" / "run_interval_fluid_validation.py",
        ROOT / "scripts" / "build_plos_v8_tables_figures.py",
        ROOT / "remediation_20260725" / "results" / "prespecified_clinical_outcomes.csv",
        ROOT / "remediation_20260725" / "results" / "calendar_later_missingness.csv",
        ROOT / "remediation_20260725" / "results" / "calendar_era_patient_overlap_counts.csv",
        ROOT / "tables_plos_v8" / "table1_expert_performance.csv",
        ROOT / "tables_plos_v8" / "table3_clinical_validation.csv",
        ROOT / "tables_plos_v8" / "tables_manifest.csv",
        ROOT / "figure_source_data_plos_v4" / "Fig1A_analytical_roles.csv",
        ROOT / "figure_source_data_plos_v4" / "Fig1B_patient_overlap.csv",
        ROOT / "figure_source_data_plos_v4" / "Fig5A_B_calendar_later_remediation.csv",
        ROOT / "figure_source_data_plos_v4" / "Fig6C_oos_incremental_r2.csv",
        ROOT / "figure_source_data_plos_v4" / "source_data_manifest.csv",
        ROOT / "figures_plos_v4" / "Fig1.png",
        ROOT / "figures_plos_v4" / "Fig6.pdf",
        ROOT / "docs" / "PROTOCOL_ADDENDUM_20260725.md",
        ROOT / "docs" / "plos_v8_aggregate_source_map.md",
        ROOT / "qa" / "public_release_privacy_audit.json",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in required)


def test_superseded_confusion_and_calibration_assets_are_absent():
    superseded = {
        ROOT / "figure_source_data_plos_v4" / "Fig4A_confusion_counts.csv",
        ROOT / "figure_source_data_plos_v4" / "Fig4B_calibration_bins.csv",
        ROOT / "figure_source_data_plos_v4" / "Fig4C_calibration_metrics.csv",
    }
    assert not any(path.exists() for path in superseded)


def test_superseded_current_output_directories_are_absent():
    assert not (ROOT / "remediation").exists()
    assert not (ROOT / "tables").exists()
    assert not (ROOT / "figure_source_data").exists()
    assert not (ROOT / "figures").exists()


def test_clean_reproduction_has_no_undeclared_ripgrep_dependency():
    source = (
        ROOT
        / "remediation_20260725"
        / "scripts"
        / "run_statistical_remediation.py"
    ).read_text(encoding="utf-8")
    assert '["rg", "--files"' not in source
    assert "PROJECT.parents[1]" not in source
    assert '"PHYSIONET_DATA_ROOT"' in source


def test_comparator_respects_configured_mimic_cxr_root():
    source = (
        ROOT
        / "remediation_20260725"
        / "scripts"
        / "run_comparator_analysis.py"
    ).read_text(encoding="utf-8")
    assert 'os.environ.get(' in source
    assert '"MIMIC_CXR_ROOT"' in source
