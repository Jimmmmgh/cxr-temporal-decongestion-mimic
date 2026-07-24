from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures_plos_v2"
OUTPUT = ROOT / "submission_plos_digital_health" / "figures"

MAPPING = {f"Fig{number}": f"Fig{number}" for number in range(1, 7)}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for destination_stem, source_stem in MAPPING.items():
        png = SOURCE / f"{source_stem}.png"
        source_tif = SOURCE / f"{source_stem}.tif"
        pdf = SOURCE / f"{source_stem}.pdf"
        tif = OUTPUT / f"{destination_stem}.tif"
        pdf_destination = OUTPUT / f"{destination_stem}_vector.pdf"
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
            }
        )
    audit = {
        "status": "PASS",
        "figure_count": len(records),
        "source_version": "PLOS figures v2, full redraw",
        "tiff_format": "RGB, LZW-compressed, 600 dpi",
        "records": records,
    }
    (OUTPUT / "figure_file_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
