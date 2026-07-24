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
        ROOT / "scripts" / "make_plos_figures_v2.py",
        ROOT / "results" / "expert_model_performance_biovilt_report_clinicalholdout.csv",
        ROOT / "results" / "interval_fluid_validation_clinicalholdout.csv",
        ROOT / "tables" / "tableS9_clinical_missingness.csv",
        ROOT / "figure_source_data" / "Fig5_net_balance_forest.csv",
        ROOT / "qa" / "public_release_privacy_audit.json",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in required)
