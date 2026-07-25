from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from plos_build_config import load_build_config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the exact Editorial Manager upload manifest for a PASS PLOS build."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_build_config(args.config)
    submission = config.path("submission_dir")
    audit_file = config.resolve(
        str(config.data.get("submission_audit", {}).get("audit_file", ""))
    )
    if not audit_file.is_file():
        raise RuntimeError(f"Final submission-integrity audit is missing: {audit_file}")
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    if (
        audit.get("status") != "PASS"
        or audit.get("phase") != "final"
        or audit.get("build_id") != config.build_id
    ):
        raise RuntimeError(
            f"Upload manifest requires a PASS final audit for build_id={config.build_id}."
        )

    claim_file = str(config.data["claim"]["submission_file"])
    human_file = str(config.data["human_participants"]["completed_file"])
    rows: list[dict[str, object]] = [
        {
            "upload_order": 1,
            "editorial_manager_role": "Manuscript",
            "relative_path": "01_PLOS_Digital_Health_manuscript.docx",
        },
        {
            "upload_order": 2,
            "editorial_manager_role": "Supporting Information",
            "relative_path": "02_S1_Appendix.docx",
        },
        {
            "upload_order": 3,
            "editorial_manager_role": "Cover Letter",
            "relative_path": "03_cover_letter.docx",
        },
        {
            "upload_order": 4,
            "editorial_manager_role": "Supporting Information Checklist",
            "relative_path": "05_S2_STROBE_Checklist.docx",
        },
        {
            "upload_order": 5,
            "editorial_manager_role": "Reporting Checklist or Map",
            "relative_path": claim_file,
        },
        {
            "upload_order": 6,
            "editorial_manager_role": "Human Participants Checklist",
            "relative_path": human_file,
        },
    ]
    order = len(rows) + 1
    for number in range(1, int(config.data.get("figures", {}).get("count", 6)) + 1):
        rows.append(
            {
                "upload_order": order,
                "editorial_manager_role": "Figure",
                "relative_path": f"figures/Fig{number}.tif",
            }
        )
        order += 1
    if config.data.get("upload_manifest", {}).get(
        "include_submission_fields_workbook", False
    ):
        rows.append(
            {
                "upload_order": order,
                "editorial_manager_role": "Internal submission worksheet",
                "relative_path": "04_submission_fields_READY_FOR_ENTRY.docx",
            }
        )

    for row in rows:
        path = submission / str(row["relative_path"])
        if not path.is_file():
            raise RuntimeError(f"Required upload file is missing: {path}")
        row["bytes"] = path.stat().st_size
        row["sha256"] = sha256(path)
        row["build_id"] = config.build_id

    output = submission / str(
        config.data.get("upload_manifest", {}).get("file", "upload_manifest.tsv")
    )
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite upload manifest: {output}")
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "upload_order",
                "editorial_manager_role",
                "relative_path",
                "bytes",
                "sha256",
                "build_id",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "status": "PASS",
                "build_id": config.build_id,
                "file": str(output),
                "upload_files": len(rows),
                "sha256": sha256(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
