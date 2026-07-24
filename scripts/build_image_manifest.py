from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("MIMIC_CXR_ROOT", ROOT.parents[1] / "MIMIC-CXR-JPG-2.1.0"))
RESTRICTED = ROOT / "data" / "restricted"
QA = ROOT / "qa"


def rows(frame: pd.DataFrame, dicom: str, path: str, source: str) -> pd.DataFrame:
    out = frame[[dicom, path]].copy()
    out.columns = ["dicom_id", "image_relative_path"]
    out["source"] = source
    return out


def main() -> None:
    weak = pd.read_parquet(RESTRICTED / "weak_pairs.parquet")
    expert = pd.read_parquet(RESTRICTED / "expert_pairs.parquet")
    clinical = pd.read_parquet(RESTRICTED / "clinical_pairs_all.parquet")
    manifest = pd.concat(
        [
            rows(weak, "dicom_id", "image_relative_path", "weak_current"),
            rows(weak, "previous_dicom_id", "previous_image_relative_path", "weak_previous"),
            rows(expert, "dicom_id", "current_relative_path", "expert_current"),
            rows(expert, "previous_dicom_id", "previous_relative_path", "expert_previous"),
            rows(clinical, "dicom_id", "image_relative_path", "clinical_baseline"),
            rows(
                clinical,
                "followup_dicom_id",
                "followup_image_relative_path",
                "clinical_followup",
            ),
        ],
        ignore_index=True,
    )
    path_conflicts = manifest.groupby("dicom_id")["image_relative_path"].nunique()
    if path_conflicts.max() != 1:
        raise AssertionError("A DICOM identifier mapped to multiple JPG paths.")
    manifest = (
        manifest.sort_values(["dicom_id", "source"])
        .drop_duplicates("dicom_id")
        .reset_index(drop=True)
    )
    manifest["manifest_index"] = range(len(manifest))
    manifest["exists"] = manifest["image_relative_path"].map(
        lambda value: (DATA_ROOT / value).is_file()
    )
    if not manifest["exists"].all():
        raise FileNotFoundError("The image manifest contains missing JPG files.")
    manifest.to_parquet(RESTRICTED / "image_manifest.parquet", index=False)
    audit = {
        "status": "PASS",
        "unique_images": int(len(manifest)),
        "missing_images": int((~manifest["exists"]).sum()),
        "weak_pairs": int(len(weak)),
        "expert_pairs": int(len(expert)),
        "clinical_pairs": int(len(clinical)),
    }
    (QA / "image_manifest_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
