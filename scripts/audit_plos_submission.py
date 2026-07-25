from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from PIL import Image

from plos_build_config import PlosBuildConfig, load_build_config


REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
TRACKED_LOCAL_NAMES = {
    "ins",
    "del",
    "moveFrom",
    "moveTo",
    "moveFromRangeStart",
    "moveFromRangeEnd",
    "moveToRangeStart",
    "moveToRangeEnd",
    "pPrChange",
    "rPrChange",
    "sectPrChange",
    "tblPrChange",
    "tblGridChange",
    "trPrChange",
    "tcPrChange",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_xml(blob: bytes, label: str) -> ElementTree.Element:
    try:
        return ElementTree.fromstring(blob)
    except ElementTree.ParseError as exc:
        raise RuntimeError(f"Malformed XML in {label}: {exc}") from exc


def audit_docx(path: Path) -> dict[str, Any]:
    findings: list[str] = []
    if not path.is_file():
        return {"file": path.name, "status": "FAIL", "findings": ["missing_docx"]}
    try:
        with zipfile.ZipFile(path) as archive:
            corrupt = archive.testzip()
            names = set(archive.namelist())
            if corrupt:
                findings.append(f"corrupt_zip_member:{corrupt}")
            if "word/document.xml" not in names:
                findings.append("missing_word_document_xml")
            tracked: list[str] = []
            external: list[str] = []
            comments: list[str] = []
            protected = False
            tracking_enabled = False
            for name in sorted(names):
                if name.endswith(".xml"):
                    root = parse_xml(archive.read(name), f"{path.name}:{name}")
                    for element in root.iter():
                        item = local_name(element.tag)
                        if item in TRACKED_LOCAL_NAMES:
                            tracked.append(f"{name}:{item}")
                        if item == "documentProtection":
                            protected = True
                        if item == "trackRevisions":
                            tracking_enabled = True
                    lowered = name.lower()
                    if (
                        lowered.startswith("word/comments")
                        and lowered.endswith(".xml")
                        and any(
                            local_name(element.tag) in {"comment", "commentEx"}
                            for element in root.iter()
                        )
                    ):
                        comments.append(name)
                if name.endswith(".rels"):
                    root = parse_xml(archive.read(name), f"{path.name}:{name}")
                    for relationship in root.findall(f"{{{REL_NS}}}Relationship"):
                        if relationship.attrib.get("TargetMode") == "External":
                            external.append(
                                f"{name}:{relationship.attrib.get('Type', '')}:{relationship.attrib.get('Target', '')}"
                            )
            if tracked:
                findings.append(f"tracked_changes:{len(tracked)}")
            if comments:
                findings.append(f"comments_parts:{len(comments)}")
            if external:
                findings.append(f"external_relationships:{len(external)}")
            if protected:
                findings.append("document_protection")
            if tracking_enabled:
                findings.append("track_revisions_enabled")
            macro_parts = [
                name
                for name in names
                if name.lower().endswith((".bin", ".vba", ".vbe"))
                or "vbaproject" in name.lower()
            ]
            if macro_parts:
                findings.append(f"macro_or_binary_parts:{len(macro_parts)}")
    except zipfile.BadZipFile:
        findings.append("invalid_docx_zip")
        tracked = []
        comments = []
        external = []
        protected = False
        tracking_enabled = False
        macro_parts = []
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "status": "PASS" if not findings else "FAIL",
        "findings": findings,
        "tracked_change_elements": tracked,
        "comment_parts": comments,
        "external_relationships": external,
        "document_protection": protected,
        "track_revisions_enabled": tracking_enabled,
        "macro_or_binary_parts": macro_parts,
    }


def audit_remediation_manifest(
    config: PlosBuildConfig, require_frozen: bool
) -> dict[str, Any]:
    manifest_path = config.path("remediation_manifest")
    findings: list[str] = []
    if not manifest_path.is_file():
        if require_frozen:
            findings.append("remediation_manifest_missing")
        return {
            "status": "PASS" if not findings else "FAIL",
            "file": str(manifest_path),
            "exists": False,
            "findings": findings,
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "status": "FAIL",
            "file": str(manifest_path),
            "exists": True,
            "findings": ["remediation_manifest_invalid_json"],
        }
    required_version = int(
        config.data.get("remediation", {}).get("required_schema_version", 1)
    )
    if manifest.get("schema_version") != required_version:
        findings.append("remediation_manifest_schema_version_mismatch")
    for key in ["remediation_id", "generated_at_utc", "source_commit"]:
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            findings.append(f"remediation_manifest_missing_{key}")
    summary = manifest.get("summary")
    if not isinstance(summary, dict) or not summary:
        findings.append("remediation_manifest_summary_missing_or_empty")
    files = manifest.get("files")
    file_records: list[dict[str, Any]] = []
    if not isinstance(files, dict) or not files:
        findings.append("remediation_manifest_files_missing_or_empty")
    else:
        remediation_dir = config.path("remediation_dir")
        for raw_relative, expected_hash in sorted(files.items()):
            relative = Path(str(raw_relative))
            path = (remediation_dir / relative).resolve()
            record = {
                "relative_path": relative.as_posix(),
                "expected_sha256": expected_hash,
                "exists": path.is_file(),
                "actual_sha256": sha256(path) if path.is_file() else None,
            }
            file_records.append(record)
            if relative.is_absolute() or not path.is_relative_to(remediation_dir):
                findings.append(f"remediation_manifest_path_escape:{raw_relative}")
                continue
            if not re.fullmatch(r"[0-9a-fA-F]{64}", str(expected_hash)):
                findings.append(f"remediation_manifest_invalid_sha256:{raw_relative}")
            elif not path.is_file():
                findings.append(f"remediation_manifest_file_missing:{raw_relative}")
            elif record["actual_sha256"].lower() != str(expected_hash).lower():
                findings.append(f"remediation_manifest_hash_mismatch:{raw_relative}")
    return {
        "status": "PASS" if not findings else "FAIL",
        "file": str(manifest_path),
        "exists": True,
        "sha256": sha256(manifest_path),
        "remediation_id": manifest.get("remediation_id"),
        "source_commit": manifest.get("source_commit"),
        "file_records": file_records,
        "findings": findings,
    }


def audit_docx_build_manifest(
    config: PlosBuildConfig, docx_records: list[dict[str, Any]]
) -> dict[str, Any]:
    submission = config.path("submission_dir")
    manifest_name = str(
        config.data.get("docx", {}).get(
            "build_manifest", "plos_docx_build_manifest.json"
        )
    )
    manifest_path = submission / manifest_name
    findings: list[str] = []
    if not manifest_path.is_file():
        return {
            "status": "FAIL",
            "file": str(manifest_path),
            "findings": ["docx_build_manifest_missing"],
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "status": "FAIL",
            "file": str(manifest_path),
            "findings": ["docx_build_manifest_invalid_json"],
        }
    if manifest.get("build_id") != config.build_id:
        findings.append("docx_build_manifest_build_id_mismatch")
    expected_files = [str(value) for value in config.data.get("docx", {}).get("generated_files", [])]
    if manifest.get("files") != expected_files:
        findings.append("docx_build_manifest_file_list_mismatch")
    actual_records = {record["file"]: record for record in docx_records}
    output_hashes = manifest.get("output_sha256", {})
    if not isinstance(output_hashes, dict):
        findings.append("docx_build_manifest_output_hashes_missing")
        output_hashes = {}
    for file_name in expected_files:
        record = actual_records.get(file_name)
        if record is None or record.get("status") == "FAIL" and "missing_docx" in record.get("findings", []):
            continue
        if output_hashes.get(file_name) != record.get("sha256"):
            findings.append(f"docx_build_manifest_output_hash_mismatch:{file_name}")
    input_hashes = manifest.get("input_sha256", {})
    if not isinstance(input_hashes, dict) or not input_hashes:
        findings.append("docx_build_manifest_input_hashes_missing")
    else:
        for raw_path, expected_hash in sorted(input_hashes.items()):
            path = (config.root / str(raw_path)).resolve()
            if not path.is_relative_to(config.root):
                findings.append(f"docx_build_manifest_input_path_escape:{raw_path}")
            elif not path.is_file():
                findings.append(f"docx_build_manifest_input_missing:{raw_path}")
            elif sha256(path) != expected_hash:
                findings.append(f"docx_build_manifest_input_hash_mismatch:{raw_path}")
    return {
        "status": "PASS" if not findings else "FAIL",
        "file": str(manifest_path),
        "sha256": sha256(manifest_path),
        "build_id": manifest.get("build_id"),
        "findings": findings,
    }


def audit_figure_staging(config: PlosBuildConfig) -> dict[str, Any]:
    figure_settings = config.data.get("figures", {})
    expected_count = int(figure_settings.get("count", 6))
    max_bytes = int(figure_settings.get("max_upload_bytes", 10_000_000))
    figure_dir = config.path("submission_dir") / str(
        figure_settings.get("submission_subdir", "figures")
    )
    audit_path = figure_dir / "figure_file_audit.json"
    findings: list[str] = []
    if not audit_path.is_file():
        return {
            "status": "FAIL",
            "file": str(audit_path),
            "findings": ["figure_staging_audit_missing"],
        }
    try:
        staging = json.loads(audit_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "status": "FAIL",
            "file": str(audit_path),
            "findings": ["figure_staging_audit_invalid_json"],
        }
    if staging.get("status") != "PASS":
        findings.append("figure_staging_audit_not_pass")
    if staging.get("build_id") != config.build_id:
        findings.append("figure_staging_build_id_mismatch")
    records = {
        record.get("figure"): record
        for record in staging.get("records", [])
        if isinstance(record, dict)
    }
    if len(records) != expected_count:
        findings.append("figure_staging_record_count_mismatch")
    for number in range(1, expected_count + 1):
        stem = f"Fig{number}"
        record = records.get(stem)
        tif = figure_dir / f"{stem}.tif"
        pdf = figure_dir / f"{stem}_vector.pdf"
        if record is None:
            findings.append(f"figure_staging_record_missing:{stem}")
            continue
        if not tif.is_file():
            findings.append(f"figure_tiff_missing:{stem}")
        else:
            with Image.open(tif) as image:
                dpi = image.info.get("dpi", (0, 0))
                if image.mode != "RGB":
                    findings.append(f"figure_tiff_not_rgb:{stem}")
                if min(dpi) < 599:
                    findings.append(f"figure_tiff_below_600_dpi:{stem}")
            if tif.stat().st_size > max_bytes:
                findings.append(f"figure_tiff_exceeds_size_limit:{stem}")
            if record.get("tiff_sha256") != sha256(tif):
                findings.append(f"figure_tiff_hash_mismatch:{stem}")
        if figure_settings.get("archive_vector_companions"):
            if not pdf.is_file():
                findings.append(f"figure_vector_pdf_missing:{stem}")
            elif record.get("vector_pdf_sha256") != sha256(pdf):
                findings.append(f"figure_vector_pdf_hash_mismatch:{stem}")
    source_data = sorted(config.path("figure_source_data_dir").glob("*.csv"))
    if len(source_data) < expected_count:
        findings.append("figure_source_data_file_count_below_figure_count")
    return {
        "status": "PASS" if not findings else "FAIL",
        "file": str(audit_path),
        "sha256": sha256(audit_path),
        "figure_count": expected_count,
        "source_data_files": [path.name for path in source_data],
        "findings": findings,
    }


def audit_claim(config: PlosBuildConfig, require_submission: bool) -> dict[str, Any]:
    claim = config.data.get("claim", {})
    mode = claim.get("mode")
    if mode not in {"official_44", "reporting_map"}:
        return {"status": "FAIL", "mode": mode, "findings": ["invalid_claim_mode"]}
    source = config.path("sources_dir") / str(claim.get("source_file", ""))
    findings: list[str] = []
    if not source.is_file():
        return {
            "status": "FAIL",
            "mode": mode,
            "source": str(source),
            "findings": ["missing_claim_source"],
        }
    text = source.read_text(encoding="utf-8")
    row_lines = [
        line
        for line in text.splitlines()
        if line.lstrip().startswith("|")
        and not re.match(r"^\s*\|\s*:?-{2,}", line)
        and "Reported location" not in line
        and "Reporting domain" not in line
    ]
    submission_name = str(claim.get("submission_file", ""))
    if mode == "official_44":
        numbers = []
        for line in row_lines:
            match = re.match(r"^\s*\|\s*(\d{1,2})(?:[a-z])?\s*\|", line, flags=re.IGNORECASE)
            if match:
                numbers.append(int(match.group(1)))
        if sorted(set(numbers)) != list(range(1, 45)):
            findings.append("claim_primary_items_are_not_exactly_1_through_44")
        if len(numbers) < 44:
            findings.append("claim_has_fewer_than_44_mapped_rows")
        if "reporting_map" in submission_name.lower():
            findings.append("official_claim_output_is_named_reporting_map")
    else:
        minimum = int(claim.get("minimum_domains", 1))
        if len(row_lines) < minimum:
            findings.append(f"reporting_map_has_fewer_than_{minimum}_domains")
        disclaimer = str(claim.get("required_disclaimer", "")).strip().lower()
        if disclaimer and disclaimer not in text.lower():
            findings.append("reporting_map_disclaimer_missing")
        if "reporting_map" not in submission_name.lower():
            findings.append("reporting_map_output_filename_is_not_honest")
        if "checklist" in submission_name.lower():
            findings.append("reporting_map_output_filename_claims_checklist")
    submission_file = config.path("submission_dir") / submission_name
    if require_submission and not submission_file.is_file():
        findings.append("claim_submission_file_missing")
    elif require_submission and mode == "reporting_map":
        try:
            with zipfile.ZipFile(submission_file) as archive:
                document = parse_xml(
                    archive.read("word/document.xml"),
                    f"{submission_file.name}:word/document.xml",
                )
            output_text = " ".join(
                element.text or ""
                for element in document.iter()
                if local_name(element.tag) == "t"
            )
            if "S3 Reporting map. CLAIM 2024" not in output_text:
                findings.append("reporting_map_docx_heading_is_not_honest")
            if disclaimer and disclaimer not in output_text.lower():
                findings.append("reporting_map_docx_disclaimer_missing")
        except (zipfile.BadZipFile, KeyError, RuntimeError):
            findings.append("reporting_map_docx_cannot_be_inspected")
    return {
        "status": "PASS" if not findings else "FAIL",
        "mode": mode,
        "source": str(source),
        "source_sha256": sha256(source),
        "mapped_rows": len(row_lines),
        "submission_file": submission_name,
        "findings": findings,
    }


def audit_human_participants(
    config: PlosBuildConfig, require_completed: bool
) -> dict[str, Any]:
    item = config.data.get("human_participants", {})
    required = bool(item.get("required", False))
    findings: list[str] = []
    official_name = str(item.get("official_template_name", ""))
    completed_name = str(item.get("completed_file", ""))
    status_name = str(item.get("status_file", ""))
    if required:
        version = str(item.get("official_template_version", ""))
        if version not in official_name or version not in completed_name:
            findings.append("human_participants_template_version_not_in_filename")
        if not completed_name.lower().endswith(".pdf"):
            findings.append("human_participants_completed_file_must_be_pdf")
    completed = config.path("submission_dir") / completed_name
    status_file = config.path("submission_dir") / status_name
    status_data: dict[str, Any] | None = None
    if require_completed and required:
        if not completed.is_file():
            findings.append("completed_human_participants_checklist_missing")
        else:
            if completed.stat().st_size < 10_000:
                findings.append("completed_human_participants_checklist_too_small")
            if completed.read_bytes()[:5] != b"%PDF-":
                findings.append("completed_human_participants_checklist_not_pdf")
        if not status_file.is_file():
            findings.append("human_participants_status_file_missing")
        else:
            try:
                status_data = json.loads(status_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                findings.append("human_participants_status_file_invalid_json")
            if status_data is not None:
                expected_status = str(item.get("required_status", "COMPLETE"))
                if status_data.get("status") != expected_status:
                    findings.append("human_participants_status_not_complete")
                if item.get("require_author_verification") and status_data.get(
                    "author_verified"
                ) is not True:
                    findings.append("human_participants_author_verification_missing")
                if completed.is_file() and status_data.get(
                    "completed_file_sha256"
                ) != sha256(completed):
                    findings.append("human_participants_completed_file_hash_mismatch")
                if status_data.get("official_template_version") != item.get(
                    "official_template_version"
                ):
                    findings.append("human_participants_template_version_mismatch")
                if status_data.get("official_template_name") != item.get(
                    "official_template_name"
                ):
                    findings.append("human_participants_template_name_mismatch")
                for key in [
                    "completed_at_utc",
                    "completed_by",
                    "author_verified_at_utc",
                ]:
                    if not isinstance(status_data.get(key), str) or not status_data[
                        key
                    ].strip():
                        findings.append(f"human_participants_{key}_missing")
    return {
        "status": "PASS" if not findings else "FAIL",
        "required": required,
        "official_template_name": official_name,
        "completed_file": completed_name,
        "status_file": status_name,
        "status_data": status_data,
        "findings": findings,
    }


def audit_word_render(
    config: PlosBuildConfig, docx_records: list[dict[str, Any]]
) -> dict[str, Any]:
    word = config.data.get("word_render", {})
    audit_file = config.resolve(str(word.get("audit_file", "")))
    review_file = config.resolve(str(word.get("visual_review_file", "")))
    findings: list[str] = []
    if not audit_file.is_file():
        return {
            "status": "FAIL",
            "audit_file": str(audit_file),
            "findings": ["word_render_audit_missing"],
        }
    try:
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "status": "FAIL",
            "audit_file": str(audit_file),
            "findings": ["word_render_audit_invalid_json"],
        }
    rendered = {
        record.get("file"): record
        for record in audit.get("documents", [])
        if isinstance(record, dict)
    }
    for document in docx_records:
        rendered_record = rendered.get(document["file"])
        if rendered_record is None:
            findings.append(f"word_render_missing:{document['file']}")
            continue
        if rendered_record.get("docx_sha256") != document.get("sha256"):
            findings.append(f"word_render_docx_hash_mismatch:{document['file']}")
        if int(rendered_record.get("page_count", 0)) < 1:
            findings.append(f"word_render_page_count_invalid:{document['file']}")
        if int(rendered_record.get("png_page_count", 0)) != int(
            rendered_record.get("page_count", 0)
        ):
            findings.append(f"word_render_png_page_count_mismatch:{document['file']}")
    if word.get("require_visual_pass"):
        if not review_file.is_file():
            findings.append("word_visual_review_missing")
        else:
            try:
                review = json.loads(review_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                review = {}
                findings.append("word_visual_review_invalid_json")
            if review.get("status") != "PASS":
                findings.append("word_visual_review_not_pass")
            if review.get("render_audit_sha256") != sha256(audit_file):
                findings.append("word_visual_review_render_audit_hash_mismatch")
            reviewed_hashes = review.get("reviewed_docx_sha256", {})
            for document in docx_records:
                if reviewed_hashes.get(document["file"]) != document.get("sha256"):
                    findings.append(
                        f"word_visual_review_docx_hash_mismatch:{document['file']}"
                    )
            review_findings = review.get("findings", {})
            for name in [
                "clipping",
                "text_overlap",
                "broken_tables",
                "orphan_headings",
                "missing_pages",
                "unreadable_text",
            ]:
                if review_findings.get(name) is not False:
                    findings.append(f"word_visual_review_unresolved:{name}")
    return {
        "status": "PASS" if not findings else "FAIL",
        "audit_file": str(audit_file),
        "audit_sha256": sha256(audit_file),
        "visual_review_file": str(review_file),
        "findings": findings,
    }


def run_audit(config: PlosBuildConfig, phase: str) -> dict[str, Any]:
    require_submission = phase in {"submission", "final"}
    require_final = phase == "final"
    findings: list[str] = []
    remediation = audit_remediation_manifest(config, require_frozen=require_submission)
    if remediation["status"] != "PASS":
        findings.extend(f"remediation:{item}" for item in remediation["findings"])
    claim = audit_claim(config, require_submission=require_submission)
    human = audit_human_participants(config, require_completed=require_submission)
    if claim["status"] != "PASS":
        findings.extend(f"claim:{item}" for item in claim["findings"])
    if human["status"] != "PASS":
        findings.extend(f"human_participants:{item}" for item in human["findings"])
    docx_records: list[dict[str, Any]] = []
    docx_manifest: dict[str, Any] | None = None
    figures: dict[str, Any] | None = None
    if require_submission:
        submission = config.path("submission_dir")
        generated = config.data.get("docx", {}).get("generated_files", [])
        for name in generated:
            record = audit_docx(submission / str(name))
            docx_records.append(record)
            if record["status"] != "PASS":
                findings.extend(
                    f"docx:{record['file']}:{item}" for item in record["findings"]
                )
        docx_manifest = audit_docx_build_manifest(config, docx_records)
        if docx_manifest["status"] != "PASS":
            findings.extend(
                f"docx_manifest:{item}" for item in docx_manifest["findings"]
            )
        figures = audit_figure_staging(config)
        if figures["status"] != "PASS":
            findings.extend(f"figures:{item}" for item in figures["findings"])
    render: dict[str, Any] | None = None
    if require_final:
        render = audit_word_render(config, docx_records)
        if render["status"] != "PASS":
            findings.extend(f"word_render:{item}" for item in render["findings"])
    return {
        "status": "PASS" if not findings else "FAIL",
        "phase": phase,
        "build_id": config.build_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_file": str(config.file),
        "config_sha256": sha256(config.file),
        "remediation_manifest": remediation,
        "claim": claim,
        "human_participants": human,
        "documents": docx_records,
        "docx_build_manifest": docx_manifest,
        "figures": figures,
        "word_render": render,
        "findings": findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fail-closed integrity audit for a configured PLOS submission build."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--phase",
        choices=["config", "submission", "final"],
        default="final",
    )
    parser.add_argument(
        "--output",
        help="Optional audit JSON destination. Defaults to submission_audit.audit_file for submission/final phases.",
    )
    args = parser.parse_args()
    config = load_build_config(args.config)
    audit = run_audit(config, args.phase)
    output: Path | None = None
    if args.output:
        output = config.resolve(args.output)
    elif args.phase in {"submission", "final"}:
        configured = config.data.get("submission_audit", {}).get("audit_file")
        if configured:
            output = config.resolve(str(configured))
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if audit["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
