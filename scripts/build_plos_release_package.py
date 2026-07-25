from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from plos_build_config import expand_placeholders, load_build_config


ROOT = Path(__file__).resolve().parents[1]
LEGACY_RELEASE_ROOT = ROOT / "release"
LEGACY_PACKAGE_NAME = "plos_digital_health_submission_package_final_v7_20260724"

ROOT_FILES = [
    "PLOS_RELEASE_README_V7.md",
    "PLOS_FINAL_QA_REPORT_V7.md",
    "PLOS_SUBMISSION_OPERATION_AUDIT_20260724.md",
    "PLOS_FIGURE_REDESIGN_REPORT.md",
    "PROTOCOL_AMENDMENT_20260723.md",
    "STATISTICAL_ANALYSIS_PLAN.md",
    "research_proposal.md",
    "environment_versions.txt",
    "pytest.ini",
]

RESULT_FILES = [
    "clinical_associations_biovilt_report.csv",
    "expert_calibration_bins.csv",
    "expert_confusion_matrix.csv",
    "expert_model_performance_biovilt_report_clinicalholdout.csv",
    "expert_model_performance_biovilt_report_clinicalholdout_stabledevice.csv",
    "expert_robustness.csv",
    "interval_fluid_validation_clinicalholdout.csv",
    "interval_fluid_validation_clinicalholdout_currentonly.csv",
    "interval_fluid_validation_clinicalholdout_stabledevice_model.csv",
    "report_label_validation.csv",
    "report_label_validation_by_class.csv",
    "report_label_validation_confusion.csv",
]

QA_FILES = [
    "biovilt_embedding_audit.json",
    "biovilt_report_clinicalholdout_model_audit.json",
    "biovilt_report_clinicalholdout_stabledevice_model_audit.json",
    "clinical_cohort_audit.json",
    "expert_robustness_audit.json",
    "figure_audit.json",
    "image_manifest_audit.json",
    "interval_fluid_balance_audit.json",
    "interval_fluid_validation_audit_clinicalholdout.json",
    "interval_fluid_validation_audit_clinicalholdout_currentonly.json",
    "interval_fluid_validation_audit_clinicalholdout_stabledevice_model.json",
    "pair_cohort_audit.json",
    "publication_tables_audit.json",
    "report_label_validation_audit.json",
    "report_progression_label_audit.json",
    "plos_docx_schema_audit_v7.json",
    "plos_test_audit_v7.json",
    "plos_word_render_audit_v7.json",
    "plos_figure_v3_audit.json",
    "plos_figures_v3_contact_sheet_color.png",
    "plos_figures_v3_contact_sheet_grayscale.png",
    "public_github_release_audit.json",
]

TEXT_SUFFIXES = {".md", ".py", ".sql", ".js", ".json", ".csv", ".tsv", ".txt", ".bib", ".xml"}
FORBIDDEN_SUFFIXES = {".jpg", ".jpeg", ".dcm", ".parquet", ".pt", ".pth", ".safetensors", ".npy", ".npz", ".log", ".pid"}
DIRECT_ID_COLUMNS = {"subject_id", "hadm_id", "stay_id", "study_id", "dicom_id", "note_id"}
ABSOLUTE_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\")
STATIC_SECRET = re.compile(
    r"(?i)(?:password|passwd|api[_-]?key|secret|access[_-]?token)\s*[:=]\s*['\"][^'\"]{4,}['\"]"
)


def selected_sources(config=None) -> list[Path]:
    root = config.root if config else ROOT
    if config:
        patterns = config.data.get("release", {}).get("include_globs", [])
        if not isinstance(patterns, list) or not patterns:
            raise RuntimeError("Configured release requires non-empty release.include_globs.")
        paths: list[Path] = []
        for raw_pattern in patterns:
            pattern = expand_placeholders(str(raw_pattern), config.data).replace("\\", "/")
            paths.extend(sorted(root.glob(pattern)))
        return sorted(
            {path for path in paths if path.is_file()},
            key=lambda path: path.relative_to(root).as_posix(),
        )

    paths = [root / name for name in ROOT_FILES]
    for directory, patterns in {
        "manuscript_plos": ["*.md", "*.json"],
        "submission_plos_digital_health_v7": [
            "01_PLOS_Digital_Health_manuscript.docx",
            "02_S1_Appendix.docx",
            "03_cover_letter.docx",
            "04_submission_fields_READY_FOR_ENTRY.docx",
            "05_S2_STROBE_Checklist.docx",
            "06_S3_CLAIM_2024_Checklist.docx",
            "plos_docx_build_manifest.json",
            "figures/*.json",
            "figures/*.tif",
            "figures/*.pdf",
        ],
        "tables_plos": ["*.csv"],
        "figures_plos_v3": ["*.png", "*.pdf"],
        "figure_source_data_plos_v3": ["*.csv"],
        "scripts": ["*.py", "*.js"],
        "sql": ["*.sql"],
        "tests": ["*.py"],
        "sources": [
            "plos_digital_health_journal_check_20260723.md",
            "research_plos_submission_operations_20260723.md",
            "research_plos_submission_requirements_20260724.md",
            "research_plos_reviewer_candidates_20260724.md",
            "references_verified.csv",
            "literature_screening_20260722.md",
            "README.md",
        ],
    }.items():
        for pattern in patterns:
            paths.extend(sorted((root / directory).glob(pattern)))
    paths.extend(root / "results" / name for name in RESULT_FILES)
    paths.extend(root / "qa" / name for name in QA_FILES)
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def text_blobs(path: Path) -> list[tuple[str, str]]:
    if path.suffix.lower() in TEXT_SUFFIXES:
        return [(path.name, path.read_text(encoding="utf-8", errors="replace"))]
    if path.suffix.lower() == ".docx":
        blobs: list[tuple[str, str]] = []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".xml"):
                    blobs.append((f"{path.name}:{name}", archive.read(name).decode("utf-8", errors="replace")))
        return blobs
    return []


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a privacy-gated PLOS release package."
    )
    parser.add_argument(
        "--config",
        help="Optional unified PLOS build configuration. Omit to retain the legacy v7 package.",
    )
    args = parser.parse_args()
    config = load_build_config(args.config) if args.config else None
    root = config.root if config else ROOT
    release_root = config.path("release_dir") if config else LEGACY_RELEASE_ROOT
    package_name = (
        str(config.data.get("release", {}).get("package_name"))
        if config
        else LEGACY_PACKAGE_NAME
    )
    if not package_name or package_name == "None":
        raise RuntimeError("Configured release requires release.package_name.")
    package = release_root / package_name
    zip_path = release_root / f"{package_name}.zip"

    sources = selected_sources(config)
    missing = [str(path.relative_to(root)) for path in sources if not path.is_file()]
    if config:
        required = [
            config.resolve(str(value))
            for value in config.data.get("release", {}).get("required_files", [])
        ]
        missing.extend(
            str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
            for path in required
            if not path.is_file()
        )
        integrity_path = config.resolve(
            str(config.data.get("submission_audit", {}).get("audit_file", ""))
        )
        if integrity_path.is_file():
            integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
            if (
                integrity.get("status") != "PASS"
                or integrity.get("phase") != "final"
                or integrity.get("build_id") != config.build_id
            ):
                raise RuntimeError(
                    "Configured release requires a PASS final submission-integrity audit "
                    f"for build_id={config.build_id}."
                )
    if missing:
        raise RuntimeError(f"Missing release inputs: {missing}")
    if package.exists() or zip_path.exists():
        raise RuntimeError(
            f"Release target already exists; refusing to overwrite: {package_name}"
        )

    forbidden_payloads: list[str] = []
    absolute_paths: list[str] = []
    static_secrets: list[str] = []
    patient_level_csvs: list[dict[str, object]] = []

    for source in sources:
        relative = source.relative_to(root).as_posix()
        if source.suffix.lower() in FORBIDDEN_SUFFIXES or relative.startswith(("data/", "models/", "vendor/")):
            forbidden_payloads.append(relative)
        if source.suffix.lower() == ".csv":
            with source.open("r", encoding="utf-8-sig", newline="") as handle:
                header = next(csv.reader(handle), [])
            identifiers = sorted(DIRECT_ID_COLUMNS.intersection(header))
            if identifiers:
                patient_level_csvs.append({"file": relative, "identifier_columns": identifiers})
        for blob_name, blob in text_blobs(source):
            if ABSOLUTE_WINDOWS_PATH.search(blob):
                absolute_paths.append(blob_name)
            if STATIC_SECRET.search(blob):
                static_secrets.append(blob_name)

    findings = {
        "forbidden_payloads": sorted(set(forbidden_payloads)),
        "patient_level_csvs": patient_level_csvs,
        "absolute_windows_paths": sorted(set(absolute_paths)),
        "static_credential_literals": sorted(set(static_secrets)),
    }
    status = "PASS" if all(not value for value in findings.values()) else "FAIL"
    privacy = {
        "status": status,
        "scanned_source_files": len(sources),
        "release_boundary": "Aggregate results, code, audit summaries, PLOS figures, and writing artifacts only.",
        "excluded_by_design": [
            "data/restricted",
            "raw radiographs and reports",
            "patient-level derived tables",
            "embeddings, predictions, and model weights",
            "local databases and credentials",
            "vendor repositories, logs, process identifiers, render caches, and validator dependencies",
        ],
        **findings,
    }
    qa_dir = config.path("qa_dir") if config else root / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    privacy_path = qa_dir / (
        "plos_privacy_scan_v8.json" if config else "plos_privacy_scan_v7.json"
    )
    privacy_path.write_text(json.dumps(privacy, indent=2), encoding="utf-8")
    if status != "PASS":
        raise RuntimeError(f"PLOS release privacy gate failed: {json.dumps(findings)}")

    package.mkdir(parents=True)
    for source in sources:
        relative = source.relative_to(root)
        destination = package / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    privacy_destination = package / privacy_path.relative_to(root)
    privacy_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(privacy_path, privacy_destination)

    manifest_rows = []
    for path in sorted(
        (item for item in package.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(package).as_posix(),
    ):
        manifest_rows.append(
            (path.relative_to(package).as_posix(), path.stat().st_size, sha256(path))
        )
    manifest = package / "release_manifest.tsv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["relative_path", "bytes", "sha256"])
        writer.writerows(manifest_rows)

    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in sorted(
            (item for item in package.rglob("*") if item.is_file()),
            key=lambda item: item.relative_to(release_root).as_posix(),
        ):
            archive.write(path, path.relative_to(release_root).as_posix())

    with zipfile.ZipFile(zip_path) as archive:
        corrupt_member = archive.testzip()
        zip_members = len(archive.infolist())
    if corrupt_member is not None:
        raise RuntimeError(f"ZIP integrity check failed at {corrupt_member}")

    zip_hash = sha256(zip_path)
    sidecar = release_root / f"{package_name}.sha256.txt"
    sidecar.write_text(f"{zip_hash}  {zip_path.name}\n", encoding="ascii")
    github_audit = json.loads(
        (root / "qa" / "public_github_release_audit.json").read_text(encoding="utf-8")
    )
    sources_dir = config.path("sources_dir") if config else root / "manuscript_plos"
    compliance = json.loads(
        (sources_dir / "plos_source_compliance.json").read_text(encoding="utf-8")
    )
    audit = {
        "status": "PASS",
        "build_id": config.build_id if config else "legacy_v7",
        "package_name": package_name,
        "files_in_manifest": len(manifest_rows),
        "zip_members": zip_members,
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": zip_hash,
        "zip_integrity": "PASS",
        "privacy_scan": "PASS",
        "contains_restricted_patient_level_data": False,
        "public_repository": "https://github.com/Jimmmmgh/cxr-temporal-decongestion-mimic",
        "public_repository_commit": github_audit["commit"],
        "public_repository_release_tag": github_audit["release_tag"],
        "technical_submission_ready": compliance["technical_submission_ready"],
        "author_signoff_required": compliance["author_signoff_required"],
        "submission_ready": compliance["submission_ready"],
        "author_actions": compliance["author_actions"],
    }
    audit_path = qa_dir / (
        "plos_release_package_audit_v8.json"
        if config
        else "plos_release_package_audit_v7.json"
    )
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
