"""Populate the official PLOS Human Participants Research Checklist.

The script is fail-closed: it will not create the final submission filename
unless ``--author-verified`` is explicitly provided. Before author verification,
use an output filename containing ``DRAFT`` under a QA directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter


FINAL_NAME = "07_PLOS_Human_Participants_Research_Checklist_2026.pdf"
DEFAULT_EXPLANATION = (
    "Retrospective secondary analysis of anonymized, controlled-access MIMIC "
    "data. The BIDMC IRB waived consent and approved source-data sharing. The "
    "authors had no direct identifiers, participant contact, intervention, "
    "re-identification, or commercial purpose. Additional review was not sought "
    "under Article 32(2) of China's 2023 Measures for Ethical Review of Life "
    "Science and Medical Research Involving Humans, which permits exemption for "
    "qualifying research using anonymized information. Institutional "
    "applicability requires corresponding-author confirmation."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--q1-option",
        choices=("uploaded", "na", "unselected"),
        default="unselected",
    )
    parser.add_argument(
        "--q2-option",
        choices=("completed", "na"),
        default="na",
    )
    parser.add_argument(
        "--q3-option",
        choices=("completed", "na", "unselected"),
        default="unselected",
    )
    parser.add_argument("--q2-lines", required=True)
    parser.add_argument("--q3-lines", required=True)
    parser.add_argument("--ethics-explanation", default=DEFAULT_EXPLANATION)
    parser.add_argument("--author-verified", action="store_true")
    parser.add_argument("--audit", type=Path)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.output.name == FINAL_NAME and not args.author_verified:
        raise RuntimeError(
            "Refusing to create the final submission checklist before author "
            "verification. Use a DRAFT filename or pass --author-verified after "
            "the corresponding author has confirmed the checklist."
        )
    if not args.author_verified and "DRAFT" not in args.output.name.upper():
        raise RuntimeError(
            "Unverified checklist output must contain DRAFT in its filename."
        )
    if args.author_verified and (
        args.q1_option == "unselected" or args.q3_option == "unselected"
    ):
        raise RuntimeError(
            "Author-verified output requires explicit Q1 and Q3 selections."
        )

    reader = PdfReader(args.input)
    expected_fields = {
        "Uploaded",
        "NA",
        "all countries where data collection took place",
        "Please state the line numbers in the Methods where this is reported 1",
        "Please state the line numbers in the Methods where this is reported 2",
        "Completed",
        "Please state the line numbers in the Methods where this is reported 1_2",
        "Please state the line numbers in the Methods where this is reported 2_2",
        "Completed_2",
    }
    actual_fields = set((reader.get_fields() or {}).keys())
    if actual_fields != expected_fields:
        raise RuntimeError(
            f"Unexpected official checklist field set: {sorted(actual_fields)}"
        )

    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    writer.set_need_appearances_writer(True)
    values = {
        "Uploaded": ("X", "/Helv", 11.0)
        if args.q1_option == "uploaded"
        else "",
        "NA": ("X", "/Helv", 11.0) if args.q1_option == "na" else "",
        "all countries where data collection took place": (
            args.ethics_explanation,
            "/Helv",
            6.7,
        ),
        "Please state the line numbers in the Methods where this is reported 1": (
            args.q2_lines,
            "/Helv",
            8.0,
        ),
        # The official form's internal field names do not match the visible
        # labels: this field renders beside Q2 "Completed".
        "Please state the line numbers in the Methods where this is reported 2": (
            ("X", "/Helv", 11.0) if args.q2_option == "completed" else ""
        ),
        # This field renders beside Q2 "N/A".
        "Completed": ("X", "/Helv", 11.0) if args.q2_option == "na" else "",
        "Please state the line numbers in the Methods where this is reported 1_2": (
            args.q3_lines,
            "/Helv",
            8.0,
        ),
        # This field renders beside Q3 "Completed".
        "Please state the line numbers in the Methods where this is reported 2_2": (
            ("X", "/Helv", 11.0) if args.q3_option == "completed" else ""
        ),
        # This field renders beside Q3 "N/A".
        "Completed_2": (
            ("X", "/Helv", 11.0) if args.q3_option == "na" else ""
        ),
    }
    writer.update_page_form_field_values(
        None,
        values,
        auto_regenerate=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        writer.write(handle)

    audit = {
        "status": "AUTHOR_VERIFIED" if args.author_verified else "DRAFT",
        "official_template": str(args.input),
        "official_template_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "q1_selected": (
            None
            if args.q1_option == "unselected"
            else ("Uploaded" if args.q1_option == "uploaded" else "N/A")
        ),
        "q2_selected": "Completed" if args.q2_option == "completed" else "N/A",
        "q2_methods_lines": args.q2_lines,
        "q3_selected": (
            None
            if args.q3_option == "unselected"
            else ("Completed" if args.q3_option == "completed" else "N/A")
        ),
        "q3_methods_lines": args.q3_lines,
        "author_verified": bool(args.author_verified),
    }
    audit_path = args.audit or args.output.with_suffix(".audit.json")
    audit_path.write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
