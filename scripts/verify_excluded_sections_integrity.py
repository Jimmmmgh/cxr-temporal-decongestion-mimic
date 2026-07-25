"""Verify that user-excluded manuscript sections remain byte-equivalent.

The baseline stores only hashes and byte counts. This checker deliberately
does not print the excluded text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BASELINE = (
    PROJECT
    / "remediation_20260725"
    / "qa"
    / "excluded_sections_integrity_baseline.json"
)


def digest(text: str) -> tuple[str, int]:
    payload = text.encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), len(payload)


def manuscript_section(text: str) -> str:
    start = text.index("### Use of artificial intelligence tools")
    end = text.index("## Results", start) + len("## Results")
    while end < len(text) and text[end] == "\n":
        end += 1
    return text[start:end]


def submission_fields_section(text: str) -> str:
    start = text.index("## Artificial intelligence tools disclosure")
    end = text.index("## Related work and originality", start)
    return text[start:end]


def main() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    extractors = {
        "manuscript_plos/manuscript_plos.md": manuscript_section,
        "manuscript_plos/submission_fields_READY_FOR_ENTRY.md": (
            submission_fields_section
        ),
    }
    records: list[dict[str, object]] = []
    for relative_path, extractor in extractors.items():
        text = (PROJECT / relative_path).read_text(encoding="utf-8")
        actual_hash, actual_bytes = digest(extractor(text))
        expected = baseline["sections"][relative_path]
        passed = (
            actual_hash == expected["sha256"]
            and actual_bytes == expected["utf8_bytes"]
        )
        records.append(
            {
                "file": relative_path,
                "status": "PASS" if passed else "FAIL",
                "expected_sha256": expected["sha256"],
                "actual_sha256": actual_hash,
                "expected_utf8_bytes": expected["utf8_bytes"],
                "actual_utf8_bytes": actual_bytes,
            }
        )
    result = {
        "status": (
            "PASS"
            if all(record["status"] == "PASS" for record in records)
            else "FAIL"
        ),
        "records": records,
    }
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
