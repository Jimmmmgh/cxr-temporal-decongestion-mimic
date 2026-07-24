"""Extract frozen BioViL-T temporal embeddings for study image pairs.

The output is restricted row-level research data. It contains no pixels, but
retains DICOM-derived pair keys so that it can be joined back to local cohorts.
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


PROJECT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = Path(os.environ.get("MIMIC_CXR_ROOT", PROJECT.parents[1] / "MIMIC-CXR-JPG-2.1.0"))
VENDOR_SRC = PROJECT / "vendor" / "hi-ml" / "hi-ml-multimodal" / "src"
OUTPUT = PROJECT / "data" / "restricted" / "biovilt_pair_embeddings.npz"
AUDIT = PROJECT / "qa" / "biovilt_embedding_audit.json"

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


def build_manifest() -> pd.DataFrame:
    restricted = PROJECT / "data" / "restricted"
    frames: list[pd.DataFrame] = []

    weak = pd.read_parquet(restricted / "weak_pairs.parquet")
    frames.append(
        pd.DataFrame(
            {
                "pair_key": weak["previous_dicom_id"].astype(str) + "__" + weak["dicom_id"].astype(str),
                "previous_relative_path": weak["previous_image_relative_path"],
                "current_relative_path": weak["image_relative_path"],
                "source": "weak",
            }
        )
    )

    expert = pd.read_parquet(restricted / "expert_pairs.parquet")
    expert = expert[
        expert["edema_progression"].notna() | expert["pleural_effusion_progression"].notna()
    ].copy()
    frames.append(
        pd.DataFrame(
            {
                "pair_key": expert["previous_dicom_id"].astype(str) + "__" + expert["dicom_id"].astype(str),
                "previous_relative_path": expert["previous_relative_path"],
                "current_relative_path": expert["current_relative_path"],
                "source": "expert",
            }
        )
    )

    clinical = pd.read_parquet(restricted / "clinical_pairs_all.parquet")
    frames.append(
        pd.DataFrame(
            {
                "pair_key": clinical["dicom_id"].astype(str) + "__" + clinical["followup_dicom_id"].astype(str),
                "previous_relative_path": clinical["image_relative_path"],
                "current_relative_path": clinical["followup_image_relative_path"],
                "source": "clinical",
            }
        )
    )

    manifest = pd.concat(frames, ignore_index=True)
    manifest = manifest.drop_duplicates("pair_key", keep="first").reset_index(drop=True)
    for col in ["previous_relative_path", "current_relative_path"]:
        exists = manifest[col].map(lambda value: (IMAGE_ROOT / str(value)).is_file())
        if not bool(exists.all()):
            missing = manifest.loc[~exists, col].head(10).tolist()
            raise FileNotFoundError(f"Missing image files in {col}: {missing}")
    return manifest


class PairDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame) -> None:
        self.manifest = manifest
        self.transform = create_chest_xray_transform_for_inference(resize=512, center_crop_size=448)

    def __len__(self) -> int:
        return len(self.manifest)

    def _load(self, relative_path: str) -> torch.Tensor:
        with Image.open(IMAGE_ROOT / relative_path) as image:
            image.draft("L", (512, 512))
            image = image.convert("L")
            return self.transform(image)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        row = self.manifest.iloc[index]
        return (
            row["pair_key"],
            self._load(str(row["previous_relative_path"])),
            self._load(str(row["current_relative_path"])),
        )


def main() -> None:
    started = time.time()
    manifest = build_manifest()
    existing_keys: list[str] = []
    existing_matrix = np.empty((0, 512), dtype=np.float32)
    if OUTPUT.exists():
        existing = np.load(OUTPUT)
        existing_keys = [str(value) for value in existing["pair_key"]]
        existing_matrix = existing["embedding"].astype(np.float32)
    existing_key_set = set(existing_keys)
    pending = manifest.loc[~manifest["pair_key"].isin(existing_key_set)].reset_index(drop=True)
    dataset = PairDataset(pending)
    loader = DataLoader(
        dataset,
        batch_size=160,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for BioViL-T extraction")
    device = torch.device("cuda")
    model = get_biovil_t_image_encoder()
    model.eval().to(device)

    pair_keys: list[str] = []
    embeddings: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_index, (keys, previous, current) in enumerate(loader, start=1):
            previous = previous.to(device, non_blocking=True)
            current = current.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _, pooled = model.encoder(
                    current_image=current,
                    previous_image=previous,
                    return_patch_embeddings=True,
                )
            pair_keys.extend(keys)
            embeddings.append(pooled.float().cpu().numpy())
            if batch_index % 10 == 0 or batch_index == len(loader):
                done = min(batch_index * loader.batch_size, len(dataset))
                elapsed = time.time() - started
                print(f"BioViL-T pairs {done:,}/{len(dataset):,} ({done / elapsed:.1f} pairs/s)", flush=True)

    new_matrix = (
        np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
        if embeddings
        else np.empty((0, 512), dtype=np.float32)
    )
    matrix = np.concatenate([existing_matrix, new_matrix], axis=0)
    pair_keys = existing_keys + pair_keys
    if matrix.shape != (len(pair_keys), 512) or len(pair_keys) != len(manifest):
        raise RuntimeError(f"Unexpected embedding shape: {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise RuntimeError("Non-finite BioViL-T embeddings detected")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, pair_key=np.asarray(pair_keys), embedding=matrix)
    elapsed = time.time() - started
    audit = {
        "status": "PASS",
        "model": "microsoft/BiomedVLP-BioViL-T v1.0",
        "model_license": "MIT code; model card terms apply",
        "frozen_encoder": True,
        "input_size": 448,
        "pair_count": int(len(manifest)),
        "new_pair_count": int(len(pending)),
        "embedding_dimensions": int(matrix.shape[1]),
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(elapsed, 3),
        "pairs_per_second": round(len(pending) / elapsed, 3),
        "output_sha256": sha256(OUTPUT),
        "output": OUTPUT.relative_to(PROJECT).as_posix(),
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
