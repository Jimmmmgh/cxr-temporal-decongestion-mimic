"""Extract restricted BioViL-T representations for temporal negative controls.

This script never exports pixels or identifiers outside the local remediation
directory. It creates representations for:

* prior_only: the prior radiograph encoded without a temporal comparator;
* reversed: the two radiographs supplied in reverse temporal order;
* shuffled_prior: the current radiograph paired with a prior radiograph from
  another subject within the same development/validation/expert partition.

Only weak-label pairs used by at least one target after clinical-subject
exclusion and expert-labelled pairs are included.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
OUTPUT_DIR = REMEDIATION / "data" / "restricted"
QA_DIR = REMEDIATION / "qa"
OUTPUT = OUTPUT_DIR / "temporal_comparator_embeddings.npz"
MANIFEST_OUTPUT = OUTPUT_DIR / "temporal_comparator_manifest.parquet"
IMAGE_ROOT = Path(
    os.environ.get("MIMIC_CXR_ROOT", PROJECT.parents[1] / "MIMIC-CXR-JPG-2.1.0")
)
VENDOR_SRC = PROJECT / "vendor" / "hi-ml" / "hi-ml-multimodal" / "src"
SEED = 20260725

sys.path.insert(0, str(VENDOR_SRC))
from health_multimodal.image.data.transforms import (  # noqa: E402
    create_chest_xray_transform_for_inference,
)
from health_multimodal.image.model.pretrained import (  # noqa: E402
    get_biovil_t_image_encoder,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deranged_prior_paths(frame: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Return within-partition prior paths from different subjects."""
    output = pd.Series(index=frame.index, dtype="string")
    for _, subset in frame.groupby("partition_source", sort=False):
        indices = subset.index.to_numpy()
        subjects = subset["subject_id"].to_numpy()
        if len(indices) < 2 or len(np.unique(subjects)) < 2:
            raise RuntimeError("Cannot construct a cross-subject shuffled prior")
        chosen = None
        for _ in range(10_000):
            candidate = rng.permutation(len(indices))
            if np.all(subjects[candidate] != subjects):
                chosen = candidate
                break
        if chosen is None:
            # A cyclic shift in subject-sorted order is a deterministic fallback.
            order = np.argsort(subjects, kind="stable")
            ordered_subjects = subjects[order]
            shift = 1
            while shift < len(order) and np.any(
                ordered_subjects == np.roll(ordered_subjects, shift)
            ):
                shift += 1
            if shift == len(order):
                raise RuntimeError("Failed to derange shuffled priors by subject")
            candidate = np.empty(len(order), dtype=int)
            candidate[order] = np.roll(order, shift)
            chosen = candidate
        output.loc[indices] = subset["previous_relative_path"].to_numpy()[chosen]
    return output


def build_manifest() -> pd.DataFrame:
    weak = pd.read_parquet(RESTRICTED / "weak_pairs_report_labeled.parquet")
    clinical = pd.read_parquet(
        RESTRICTED / "clinical_pairs_scored_biovilt_report_clinicalholdout.parquet",
        columns=["subject_id"],
    )
    clinical_subjects = set(clinical["subject_id"].astype(int))
    weak = weak.loc[
        ~weak["subject_id"].astype(int).isin(clinical_subjects)
        & (
            weak["edema_report_progression"].notna()
            | weak["pleural_effusion_report_progression"].notna()
        )
    ].copy()
    weak_manifest = pd.DataFrame(
        {
            "pair_key": weak["previous_dicom_id"].astype(str)
            + "__"
            + weak["dicom_id"].astype(str),
            "subject_id": weak["subject_id"].astype(int),
            "previous_relative_path": weak["previous_image_relative_path"].astype(str),
            "current_relative_path": weak["image_relative_path"].astype(str),
            "partition_source": "weak_" + weak["partition"].astype(str),
        }
    )

    expert = pd.read_parquet(RESTRICTED / "expert_pairs.parquet")
    expert = expert.loc[
        expert["edema_progression"].notna()
        | expert["pleural_effusion_progression"].notna()
    ].copy()
    expert_manifest = pd.DataFrame(
        {
            "pair_key": expert["previous_dicom_id"].astype(str)
            + "__"
            + expert["dicom_id"].astype(str),
            "subject_id": expert["subject_id"].astype(int),
            "previous_relative_path": expert["previous_relative_path"].astype(str),
            "current_relative_path": expert["current_relative_path"].astype(str),
            "partition_source": "expert",
        }
    )
    manifest = pd.concat([weak_manifest, expert_manifest], ignore_index=True)
    duplicates = manifest["pair_key"].duplicated(keep=False)
    if duplicates.any():
        duplicate_rows = manifest.loc[duplicates].sort_values("pair_key")
        inconsistent = duplicate_rows.groupby("pair_key")[
            ["subject_id", "previous_relative_path", "current_relative_path"]
        ].nunique()
        if (inconsistent > 1).any(axis=None):
            raise RuntimeError("Inconsistent duplicated temporal pair keys")
        manifest = manifest.drop_duplicates("pair_key", keep="first")
    manifest = manifest.reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    manifest["shuffled_previous_relative_path"] = _deranged_prior_paths(manifest, rng)

    path_columns = [
        "previous_relative_path",
        "current_relative_path",
        "shuffled_previous_relative_path",
    ]
    for column in path_columns:
        exists = manifest[column].map(lambda value: (IMAGE_ROOT / str(value)).is_file())
        if not bool(exists.all()):
            missing = manifest.loc[~exists, column].head(10).tolist()
            raise FileNotFoundError(f"Missing image files in {column}: {missing}")
    # Prove that the shuffled prior is from a different subject without retaining
    # the shuffled subject identifier in exported aggregate results.
    path_to_subject = (
        manifest[["previous_relative_path", "subject_id"]]
        .drop_duplicates("previous_relative_path")
        .set_index("previous_relative_path")["subject_id"]
    )
    shuffled_subject = manifest["shuffled_previous_relative_path"].map(path_to_subject)
    if shuffled_subject.isna().any():
        raise RuntimeError("Could not resolve shuffled-prior subject")
    if (shuffled_subject.astype(int) == manifest["subject_id"].astype(int)).any():
        raise RuntimeError("Shuffled-prior comparator contains same-subject pairs")
    return manifest


class ComparatorDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame) -> None:
        self.manifest = manifest
        self.transform = create_chest_xray_transform_for_inference(
            resize=512, center_crop_size=448
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def _load(self, relative_path: str) -> torch.Tensor:
        with Image.open(IMAGE_ROOT / relative_path) as image:
            image.draft("L", (512, 512))
            return self.transform(image.convert("L"))

    def __getitem__(
        self, index: int
    ) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.manifest.iloc[index]
        return (
            str(row["pair_key"]),
            self._load(str(row["previous_relative_path"])),
            self._load(str(row["current_relative_path"])),
            self._load(str(row["shuffled_previous_relative_path"])),
        )


def main() -> None:
    started = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    manifest.to_parquet(MANIFEST_OUTPUT, index=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for BioViL-T extraction")

    dataset = ComparatorDataset(manifest)
    loader = DataLoader(
        dataset,
        batch_size=96,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )
    model = get_biovil_t_image_encoder().eval().cuda()
    keys: list[str] = []
    prior_only: list[np.ndarray] = []
    reversed_order: list[np.ndarray] = []
    shuffled_prior: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_index, (batch_keys, previous, current, shuffled) in enumerate(
            loader, start=1
        ):
            previous = previous.cuda(non_blocking=True)
            current = current.cuda(non_blocking=True)
            shuffled = shuffled.cuda(non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _, prior_embedding = model.encoder(
                    current_image=previous,
                    previous_image=None,
                    return_patch_embeddings=True,
                )
                _, reversed_embedding = model.encoder(
                    current_image=previous,
                    previous_image=current,
                    return_patch_embeddings=True,
                )
                _, shuffled_embedding = model.encoder(
                    current_image=current,
                    previous_image=shuffled,
                    return_patch_embeddings=True,
                )
            keys.extend(batch_keys)
            prior_only.append(prior_embedding.float().cpu().numpy())
            reversed_order.append(reversed_embedding.float().cpu().numpy())
            shuffled_prior.append(shuffled_embedding.float().cpu().numpy())
            if batch_index % 10 == 0 or batch_index == len(loader):
                done = min(batch_index * loader.batch_size, len(dataset))
                elapsed = time.time() - started
                print(
                    f"Comparator embeddings {done:,}/{len(dataset):,} "
                    f"({done / elapsed:.1f} pairs/s)",
                    flush=True,
                )

    arrays = {
        "prior_only": np.concatenate(prior_only).astype(np.float32, copy=False),
        "reversed": np.concatenate(reversed_order).astype(np.float32, copy=False),
        "shuffled_prior": np.concatenate(shuffled_prior).astype(np.float32, copy=False),
    }
    for name, array in arrays.items():
        if array.shape != (len(manifest), 512) or not np.isfinite(array).all():
            raise RuntimeError(f"Invalid {name} embedding matrix: {array.shape}")
    if keys != manifest["pair_key"].astype(str).tolist():
        raise RuntimeError("DataLoader order did not match manifest order")
    np.savez_compressed(
        OUTPUT,
        pair_key=np.asarray(keys),
        prior_only=arrays["prior_only"],
        reversed=arrays["reversed"],
        shuffled_prior=arrays["shuffled_prior"],
    )
    elapsed = time.time() - started
    audit = {
        "status": "PASS",
        "seed": SEED,
        "pair_count": int(len(manifest)),
        "partition_counts": manifest["partition_source"].value_counts().to_dict(),
        "embedding_dimensions": 512,
        "representations": list(arrays),
        "shuffled_prior_rule": (
            "Cross-subject permutation within weak development, weak validation, "
            "or expert partition; no label used in permutation."
        ),
        "clinical_subjects_excluded_from_weak_training_rows": True,
        "expert_labels_used_for_encoder_or_training": False,
        "frozen_encoder": "microsoft/BiomedVLP-BioViL-T v1.0",
        "encoder_pretraining_domain": "MIMIC-CXR",
        "pretraining_independent_evaluation": False,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(elapsed, 3),
        "output": OUTPUT.relative_to(PROJECT).as_posix(),
        "output_sha256": sha256(OUTPUT),
        "manifest_sha256": sha256(MANIFEST_OUTPUT),
    }
    (QA_DIR / "temporal_comparator_embedding_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
