from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from plos_build_config import load_build_config


ROOT = Path(__file__).resolve().parents[1]
LEGACY_SOURCE = ROOT / "figures_plos_v3"
LEGACY_OUTPUT = ROOT / "submission_plos_digital_health_v7" / "figures"

MAPPING = {f"Fig{number}": f"Fig{number}" for number in range(1, 7)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage publication figures for a PLOS submission directory."
    )
    parser.add_argument(
        "--config",
        help="Optional unified PLOS build configuration. Omit to retain the legacy v7 paths.",
    )
    parser.add_argument("--source", help="Override the generated-figure source directory.")
    parser.add_argument("--output", help="Override the submission figure directory.")
    args = parser.parse_args()

    config = load_build_config(args.config) if args.config else None
    source = (
        Path(args.source).resolve()
        if args.source
        else config.path("figures_dir")
        if config
        else LEGACY_SOURCE
    )
    output = (
        Path(args.output).resolve()
        if args.output
        else config.path("submission_dir")
        / str(config.data.get("figures", {}).get("submission_subdir", "figures"))
        if config
        else LEGACY_OUTPUT
    )
    expected_count = (
        int(config.data.get("figures", {}).get("count", 6)) if config else 6
    )
    mapping = {
        f"Fig{number}": f"Fig{number}" for number in range(1, expected_count + 1)
    }

    if not source.is_dir():
        raise RuntimeError(f"Generated-figure source directory does not exist: {source}")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(
            f"Figure staging output is not empty; refusing to mix builds: {output}"
        )
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for destination_stem, source_stem in mapping.items():
        png = source / f"{source_stem}.png"
        source_tif = source / f"{source_stem}.tif"
        pdf = source / f"{source_stem}.pdf"
        missing = [
            str(path) for path in [png, source_tif, pdf] if not path.is_file()
        ]
        if missing:
            raise RuntimeError(
                f"{destination_stem} is missing generated figure companions: {missing}"
            )
        tif = output / f"{destination_stem}.tif"
        pdf_destination = output / f"{destination_stem}_vector.pdf"
        shutil.copy2(source_tif, tif)
        with Image.open(tif) as image:
            width, height = image.size
            dpi = image.info.get("dpi", (0, 0))
            mode = image.mode
        if mode != "RGB" or min(dpi) < 599:
            raise RuntimeError(f"{destination_stem} failed RGB/600-dpi gate: mode={mode}, dpi={dpi}")
        shutil.copy2(pdf, pdf_destination)
        records.append(
            {
                "figure": destination_stem,
                "source": source_stem,
                "word_preview_png": png.name,
                "tiff": tif.name,
                "vector_pdf": pdf_destination.name,
                "pixels": [width, height],
                "dpi": round(min(dpi)),
                "color_mode": mode,
                "tiff_bytes": tif.stat().st_size,
                "tiff_sha256": sha256(tif),
                "vector_pdf_sha256": sha256(pdf_destination),
            }
        )
    audit = {
        "status": "PASS",
        "build_id": config.build_id if config else "legacy_v7",
        "figure_count": len(records),
        "source_directory": str(source),
        "output_directory": str(output),
        "tiff_format": "RGB, LZW-compressed, 600 dpi",
        "records": records,
    }
    (output / "figure_file_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
