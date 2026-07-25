"""Build the PLOS v8 aggregate tables and six submission figures.

This generator is intentionally fail-closed:

* it reads only aggregate CSV files declared in the frozen remediation manifest;
* it verifies every manifest hash before reading any result;
* it does not read patient-level data, radiograph pixels, or manuscript sources;
* it writes only to the configured v8 table, figure, figure-source-data, and QA
  directories.

The TIFF files are RGB, LZW-compressed, 600 dpi, and checked against the PLOS
10 MB upload limit. PDF files are retained as vector companions and PNG files
are 300 dpi review copies.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from plos_build_config import PlosBuildConfig, load_build_config


PLOS_WIDTH_IN = 7.30
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
BLACK = "#202428"
GRAY = "#6C757D"
MID = "#8A939B"
GRID = "#D9DEE3"
LIGHT_BLUE = "#EAF3F8"
LIGHT_TEAL = "#EAF6F2"
LIGHT_ORANGE = "#FBF2E3"
LIGHT_GRAY = "#F2F4F5"
WHITE = "#FFFFFF"

TARGET_LABELS = {
    "edema": "Pulmonary edema",
    "pleural_effusion": "Pleural effusion",
}
MODE_LABELS = {
    "paired_original": "Paired radiographs",
    "current_only": "Current image only",
    "prior_only": "Prior image only",
    "reversed": "Reversed pair (retrained)",
    "shuffled_prior": "Shuffled prior",
    "metadata": "Metadata only",
}
MODE_ORDER = [
    "paired_original",
    "current_only",
    "prior_only",
    "shuffled_prior",
    "reversed",
    "metadata",
]


@dataclass
class BuildContext:
    config: PlosBuildConfig
    manifest: dict[str, object]
    manifest_sha256: str
    results_dir: Path
    tables_dir: Path
    figures_dir: Path
    source_data_dir: Path
    qa_dir: Path
    max_upload_bytes: int
    used_frozen_sources: set[str]
    source_records: list[dict[str, object]]
    table_records: list[dict[str, object]]
    figure_records: list[dict[str, object]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_lf(path: Path, payload: object) -> None:
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def project_relative(ctx: BuildContext, path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(ctx.config.root):
        raise RuntimeError(f"Output path escapes configured project root: {resolved}")
    return resolved.relative_to(ctx.config.root).as_posix()


def prepare_output_dirs(ctx: BuildContext) -> None:
    """Remove only prior generated files from the configured output folders."""
    targets = [
        (ctx.tables_dir, {".csv"}),
        (ctx.source_data_dir, {".csv"}),
        (ctx.figures_dir, {".png", ".pdf", ".tif", ".tiff"}),
    ]
    for directory, suffixes in targets:
        resolved = directory.resolve()
        if not resolved.is_relative_to(ctx.config.root):
            raise RuntimeError(
                f"Configured output directory escapes project root: {resolved}"
            )
        for path in resolved.iterdir():
            if path.is_file() and path.suffix.lower() in suffixes:
                path.unlink()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.7,
            "axes.edgecolor": BLACK,
            "axes.facecolor": WHITE,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "lines.linewidth": 1.25,
            "lines.markersize": 5.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def verify_manifest(config: PlosBuildConfig) -> tuple[dict[str, object], str]:
    manifest_path = config.path("remediation_manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != int(
        config.data.get("remediation", {}).get("required_schema_version", 1)
    ):
        raise RuntimeError("Remediation manifest schema version mismatch.")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("Remediation manifest does not contain a file hash map.")
    remediation_dir = config.path("remediation_dir")
    mismatches: list[str] = []
    for relative_name, expected in sorted(files.items()):
        path = (remediation_dir / str(relative_name)).resolve()
        if not path.is_relative_to(remediation_dir):
            mismatches.append(f"path_escape:{relative_name}")
        elif not path.is_file():
            mismatches.append(f"missing:{relative_name}")
        elif sha256(path) != str(expected).lower():
            mismatches.append(f"hash_mismatch:{relative_name}")
    if mismatches:
        raise RuntimeError(
            "Frozen remediation verification failed: " + "; ".join(mismatches)
        )
    return manifest, sha256(manifest_path)


def make_context(config: PlosBuildConfig) -> BuildContext:
    manifest, manifest_hash = verify_manifest(config)
    remediation_dir = config.path("remediation_dir")
    tables_dir = config.path("tables_dir")
    figures_dir = config.path("figures_dir")
    source_data_dir = config.path("figure_source_data_dir")
    qa_dir = config.path("qa_dir")
    for directory in [tables_dir, figures_dir, source_data_dir, qa_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    return BuildContext(
        config=config,
        manifest=manifest,
        manifest_sha256=manifest_hash,
        results_dir=remediation_dir / "results",
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        source_data_dir=source_data_dir,
        qa_dir=qa_dir,
        max_upload_bytes=int(
            config.data.get("figures", {}).get("max_upload_bytes", 10_000_000)
        ),
        used_frozen_sources=set(),
        source_records=[],
        table_records=[],
        figure_records=[],
    )


def frozen_csv(ctx: BuildContext, name: str) -> pd.DataFrame:
    relative = f"results/{name}"
    files = ctx.manifest.get("files", {})
    if relative not in files:
        raise RuntimeError(f"Aggregate source is not frozen in manifest: {relative}")
    path = ctx.results_dir / name
    expected = str(files[relative]).lower()
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"Aggregate source changed after manifest freeze: {relative}"
        )
    ctx.used_frozen_sources.add(relative)
    return pd.read_csv(path)


def ensure_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise RuntimeError(f"{label} is missing required columns: {missing}")


def to_float(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="raise")
    return result


def write_source_data(
    ctx: BuildContext,
    frame: pd.DataFrame,
    name: str,
    frozen_inputs: Sequence[str],
    description: str,
) -> Path:
    path = ctx.source_data_dir / name
    frame.to_csv(
        path, index=False, encoding="utf-8", lineterminator="\n"
    )
    ctx.source_records.append(
        {
            "file": name,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "frozen_inputs": list(frozen_inputs),
            "description": description,
        }
    )
    return path


def write_table(
    ctx: BuildContext,
    frame: pd.DataFrame,
    name: str,
    frozen_inputs: Sequence[str],
    description: str,
) -> Path:
    path = ctx.tables_dir / name
    frame.to_csv(
        path, index=False, encoding="utf-8", lineterminator="\n"
    )
    ctx.table_records.append(
        {
            "file": name,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "frozen_inputs": list(frozen_inputs),
            "description": description,
        }
    )
    return path


def fmt_number(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def fmt_ci(value: float, low: float, high: float, digits: int = 3) -> str:
    return (
        f"{float(value):.{digits}f} "
        f"({float(low):.{digits}f}, {float(high):.{digits}f})"
    )


def fmt_p(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    numeric = float(value)
    if numeric < 0.001:
        return "<0.001"
    return f"{numeric:.3f}"


def panel_label(ax: plt.Axes, label: str, x: float = -0.11, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        ha="left",
        va="top",
        color=BLACK,
        clip_on=False,
    )


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis is not None:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
    else:
        ax.grid(False)


def dynamic_limits(
    low: Sequence[float],
    high: Sequence[float],
    *,
    include: Sequence[float] = (),
    fraction: float = 0.10,
    minimum_span: float = 0.10,
    clamp: tuple[float, float] | None = None,
) -> tuple[float, float]:
    values = np.asarray([*low, *high, *include], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise RuntimeError("Cannot derive axis limits from empty values.")
    lower = float(values.min())
    upper = float(values.max())
    span = max(upper - lower, minimum_span)
    lower -= span * fraction
    upper += span * fraction
    if clamp is not None:
        lower = max(lower, clamp[0])
        upper = min(upper, clamp[1])
    if lower >= upper:
        raise RuntimeError("Dynamic axis limit computation collapsed.")
    return lower, upper


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    title: str,
    lines: Sequence[str],
    facecolor: str,
    edgecolor: str,
    title_size: float = 8.4,
    body_size: float = 7.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.018,
        y + height - 0.035,
        title,
        fontsize=title_size,
        fontweight="bold",
        ha="left",
        va="top",
        color=BLACK,
    )
    ax.text(
        x + 0.018,
        y + height - 0.105,
        "\n".join(lines),
        fontsize=body_size,
        linespacing=1.27,
        ha="left",
        va="top",
        color=BLACK,
    )


def arrow(
    ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color=MID,
            shrinkA=2,
            shrinkB=2,
        )
    )


def image_margin_audit(image: Image.Image) -> dict[str, object]:
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    ink = np.any(array < 248, axis=2)
    ys, xs = np.where(ink)
    if len(xs) == 0:
        return {
            "status": "FAIL",
            "finding": "blank_image",
            "minimum_ink_margin_px": 0,
        }
    margins = {
        "left": int(xs.min()),
        "right": int(rgb.width - 1 - xs.max()),
        "top": int(ys.min()),
        "bottom": int(rgb.height - 1 - ys.max()),
    }
    minimum = min(margins.values())
    return {
        "status": "PASS" if minimum >= 8 else "FAIL",
        "finding": None if minimum >= 8 else "ink_touches_export_boundary",
        "ink_margins_px": margins,
        "minimum_ink_margin_px": minimum,
    }


def save_figure(
    ctx: BuildContext,
    fig: plt.Figure,
    stem: str,
    *,
    source_files: Sequence[str],
    panel_descriptions: Sequence[str],
) -> None:
    fig.canvas.draw()
    width_in, height_in = fig.get_size_inches()
    pdf_path = ctx.figures_dir / f"{stem}.pdf"
    png_path = ctx.figures_dir / f"{stem}.png"
    tif_path = ctx.figures_dir / f"{stem}.tif"
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.14, "facecolor": WHITE}
    fig.savefig(
        pdf_path,
        format="pdf",
        metadata={
            "Creator": "Aggregate-only PLOS figure build",
            "Producer": "Matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
        **save_kwargs,
    )

    png_buffer = io.BytesIO()
    fig.savefig(png_buffer, format="png", dpi=300, **save_kwargs)
    png_buffer.seek(0)
    with Image.open(png_buffer) as image:
        png = image.convert("RGB")
        png.save(png_path, format="PNG", dpi=(300, 300), optimize=True)

    tif_buffer = io.BytesIO()
    fig.savefig(tif_buffer, format="png", dpi=600, **save_kwargs)
    tif_buffer.seek(0)
    with Image.open(tif_buffer) as image:
        tif = image.convert("RGB")
        tif.save(
            tif_path,
            format="TIFF",
            compression="tiff_lzw",
            dpi=(600, 600),
        )
    plt.close(fig)

    with Image.open(png_path) as image:
        png_dpi = [float(v) for v in image.info.get("dpi", (0.0, 0.0))]
        png_size = [int(image.width), int(image.height)]
        margin_audit = image_margin_audit(image)
        png_mode = image.mode
    with Image.open(tif_path) as image:
        tif_dpi = [float(v) for v in image.info.get("dpi", (0.0, 0.0))]
        tif_size = [int(image.width), int(image.height)]
        tif_mode = image.mode
        tif_compression = image.info.get("compression")

    findings: list[str] = []
    if png_mode != "RGB":
        findings.append("png_not_rgb")
    if min(png_dpi) < 299:
        findings.append("png_below_300_dpi")
    if tif_mode != "RGB":
        findings.append("tiff_not_rgb")
    if min(tif_dpi) < 599:
        findings.append("tiff_below_600_dpi")
    if tif_path.stat().st_size > ctx.max_upload_bytes:
        findings.append("tiff_exceeds_10mb_upload_limit")
    if margin_audit["status"] != "PASS":
        findings.append(str(margin_audit["finding"]))
    if pdf_path.stat().st_size < 1_000:
        findings.append("vector_pdf_too_small")

    ctx.figure_records.append(
        {
            "figure": stem,
            "status": "PASS" if not findings else "FAIL",
            "findings": findings,
            "canvas_inches": [round(float(width_in), 3), round(float(height_in), 3)],
            "source_data_files": list(source_files),
            "panels": list(panel_descriptions),
            "png": {
                "file": png_path.name,
                "bytes": png_path.stat().st_size,
                "sha256": sha256(png_path),
                "pixels": png_size,
                "dpi": png_dpi,
                "mode": png_mode,
                "edge_margin_audit": margin_audit,
            },
            "pdf": {
                "file": pdf_path.name,
                "bytes": pdf_path.stat().st_size,
                "sha256": sha256(pdf_path),
                "vector": True,
            },
            "tiff": {
                "file": tif_path.name,
                "bytes": tif_path.stat().st_size,
                "sha256": sha256(tif_path),
                "pixels": tif_size,
                "dpi": tif_dpi,
                "mode": tif_mode,
                "compression": tif_compression,
                "within_upload_limit": tif_path.stat().st_size
                <= ctx.max_upload_bytes,
            },
        }
    )


def build_tables(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    comparator = data["comparator"].copy()
    comparator = to_float(
        comparator,
        ["value", "ci_low", "ci_high", "expert_n", "expert_subjects"],
    )
    metric_frames: dict[str, pd.DataFrame] = {}
    for metric in [
        "macro_auroc",
        "balanced_accuracy",
        "log_loss",
        "multiclass_brier",
    ]:
        metric_frames[metric] = (
            comparator.loc[comparator["metric"].eq(metric)]
            .set_index(["target", "mode"])
            .sort_index()
        )
    rows: list[dict[str, object]] = []
    for target in ["edema", "pleural_effusion"]:
        for mode in MODE_ORDER:
            auc = metric_frames["macro_auroc"].loc[(target, mode)]
            bac = metric_frames["balanced_accuracy"].loc[(target, mode)]
            log_loss = metric_frames["log_loss"].loc[(target, mode)]
            brier = metric_frames["multiclass_brier"].loc[(target, mode)]
            rows.append(
                {
                    "Target": TARGET_LABELS[target],
                    "Model or control": MODE_LABELS[mode],
                    "Pairs": int(auc["expert_n"]),
                    "Patients": int(auc["expert_subjects"]),
                    "Macro AUROC (95% CI)": fmt_ci(
                        auc["value"], auc["ci_low"], auc["ci_high"]
                    ),
                    "Balanced accuracy (95% CI)": fmt_ci(
                        bac["value"], bac["ci_low"], bac["ci_high"]
                    ),
                    "Log loss; multiclass Brier": (
                        f'{float(log_loss["value"]):.3f}; '
                        f'{float(brier["value"]):.3f}'
                    ),
                }
            )
    write_table(
        ctx,
        pd.DataFrame(rows),
        "table1_expert_performance.csv",
        ["results/comparator_ensemble_metrics.csv"],
        "Five-seed expert-set ensemble performance and prespecified controls.",
    )

    era = data["era"].copy()
    table2 = data["characteristics"].copy()
    table2_columns = [
        "Characteristic",
        "Later-period value",
        "Missing, n (%)",
        "Definition or denominator",
    ]
    if list(table2.columns) != table2_columns:
        raise RuntimeError(
            "calendar_later_characteristics.csv must contain exactly the "
            f"submission columns {table2_columns}; found {list(table2.columns)}"
        )
    write_table(
        ctx,
        table2,
        "table2_clinical_characteristics.csv",
        ["results/calendar_later_characteristics.csv"],
        "Corrected later-period clinical characteristics with explicit missingness.",
    )

    primary = data["primary"].copy()
    selected_order = [
        "calendar_later_adjusted_primary",
        "calendar_discovery_adjusted_replication",
        "calendar_later_unadjusted_primary",
        "calendar_later_complete_case",
        "calendar_later_multiple_imputation",
        "calendar_later_exclude_rrt_thoracic_chest_tube",
        "calendar_later_exact_official_urine_output",
        "calendar_later_net_urine_only",
        "calendar_later_nonurine_output_component",
    ]
    analysis_labels = {
        "calendar_later_adjusted_primary": "Later calendar era, adjusted",
        "calendar_discovery_adjusted_replication": (
            "Earlier possible-year stratum, adjusted"
        ),
        "calendar_later_unadjusted_primary": "Later calendar era, unadjusted",
        "calendar_later_complete_case": "Later calendar era, complete case",
        "calendar_later_multiple_imputation": "Later calendar era, multiple imputation",
        "calendar_later_exclude_rrt_thoracic_chest_tube": (
            "Later calendar era, excluding RRT/thoracic-drain/chest-tube pairs"
        ),
        "calendar_later_exact_official_urine_output": (
            "Later calendar era, official urine output"
        ),
        "calendar_later_net_urine_only": "Later calendar era, urine-only net balance",
        "calendar_later_nonurine_output_component": (
            "Later calendar era, nonurine output"
        ),
    }
    endpoint_labels = {
        "interval_net_balance_ml_kg_h": "Corrected interval net balance",
        "interval_urine_output_official_ml_kg_h": "Official net urine output",
        "interval_net_urine_only_ml_kg_h": "Urine-only net balance",
        "interval_nonurine_output_ml_kg_h": "Nonurine output",
    }
    indexed = primary.set_index("analysis")
    missing = [name for name in selected_order if name not in indexed.index]
    if missing:
        raise RuntimeError(f"Primary remediation rows missing: {missing}")
    table3_rows: list[dict[str, object]] = []
    for name in selected_order:
        row = indexed.loc[name]
        p_value = row.get("p_holm_within_family")
        if pd.isna(p_value):
            p_value = row["p_value"]
        analysis_role = str(row["analysis_tier"]).replace("_", " ")
        if name == "calendar_discovery_adjusted_replication":
            analysis_role = "Era-stratified adjusted comparison"
        if name == "calendar_later_nonurine_output_component":
            analysis_role = "Component diagnostic"
        table3_rows.append(
            {
                "Analysis": analysis_labels[name],
                "Endpoint": endpoint_labels.get(row["outcome"], row["outcome"]),
                "Pairs (patients)": f'{int(row["n"])} ({int(row["subjects"])})',
                "Effect per 0.5 score (95% CI), mL/kg/h": fmt_ci(
                    row["effect_per_0_5_score"],
                    row["ci_low"],
                    row["ci_high"],
                ),
                "P value": fmt_p(p_value),
                "Analysis role": analysis_role,
            }
        )
    write_table(
        ctx,
        pd.DataFrame(table3_rows),
        "table3_clinical_validation.csv",
        ["results/calendar_later_primary_remediation.csv"],
        "Calendar-era primary, adjusted comparison, missing-data, procedure-exclusion, and component analyses.",
    )

    quality = data["quality"].copy()
    quality_table = quality[
        [
            "target",
            "quality_stratum",
            "n",
            "subjects",
            "class_counts",
            "paired_macro_auroc",
            "paired_macro_auroc_ci_low",
            "paired_macro_auroc_ci_high",
            "current_macro_auroc",
            "current_macro_auroc_ci_low",
            "current_macro_auroc_ci_high",
            "macro_auroc_difference",
            "macro_auroc_difference_ci_low",
            "macro_auroc_difference_ci_high",
            "difference_p_holm",
        ]
    ].copy()
    quality_table["target"] = quality_table["target"].map(TARGET_LABELS)
    quality_table = quality_table.rename(
        columns={
            "target": "Target",
            "quality_stratum": "Label-quality stratum",
            "n": "Pairs",
            "subjects": "Patients",
            "class_counts": "Class counts",
            "paired_macro_auroc": "Paired AUROC",
            "paired_macro_auroc_ci_low": "Paired CI low",
            "paired_macro_auroc_ci_high": "Paired CI high",
            "current_macro_auroc": "Current-only AUROC",
            "current_macro_auroc_ci_low": "Current-only CI low",
            "current_macro_auroc_ci_high": "Current-only CI high",
            "macro_auroc_difference": "Paired-current difference",
            "macro_auroc_difference_ci_low": "Difference CI low",
            "macro_auroc_difference_ci_high": "Difference CI high",
            "difference_p_holm": "Holm P",
        }
    )
    write_table(
        ctx,
        quality_table,
        "source_expert_label_quality.csv",
        ["results/expert_label_quality_stratified.csv"],
        "Expert benchmark performance stratified by label-source quality.",
    )

    pairdiff = data["pairdiff"].copy()
    pairdiff["target"] = pairdiff["target"].map(TARGET_LABELS)
    pairdiff["comparator"] = pairdiff["comparator"].map(MODE_LABELS)
    pairdiff = pairdiff.rename(
        columns={
            "target": "Target",
            "reference": "Reference",
            "comparator": "Comparator",
            "macro_auroc_difference_reference_minus_comparator": (
                "Macro AUROC difference"
            ),
            "ci_low": "CI low",
            "ci_high": "CI high",
            "p_holm": "Holm P",
            "p_fdr_bh": "BH-FDR P",
            "bootstrap_unit": "Bootstrap unit",
            "valid_bootstrap_replicates": "Bootstrap replicates",
        }
    )
    write_table(
        ctx,
        pairdiff,
        "source_comparator_differences.csv",
        ["results/comparator_pairwise_differences.csv"],
        "Patient-bootstrap paired-minus-control macro-AUROC differences.",
    )

    device = data["device"].copy()
    primary_for_supplement = primary.copy()
    nonurine_component = primary_for_supplement["analysis"].eq(
        "calendar_later_nonurine_output_component"
    )
    primary_for_supplement.loc[nonurine_component, "analysis"] = (
        "calendar_later_nonurine_output_component"
    )
    primary_for_supplement.loc[nonurine_component, "analysis_tier"] = (
        "component_diagnostic"
    )
    if "analysis_hierarchy" in primary_for_supplement.columns:
        primary_for_supplement.loc[
            nonurine_component, "analysis_hierarchy"
        ] = "post_hoc_exploratory_component_diagnostic"
    sensitivity = pd.concat(
        [
            primary_for_supplement.assign(
                source_table="calendar_later_primary_remediation"
            ),
            device.assign(source_table="calendar_later_device_sensitivity"),
        ],
        ignore_index=True,
        sort=False,
    )
    write_table(
        ctx,
        sensitivity,
        "source_calendar_later_sensitivities.csv",
        [
            "results/calendar_later_primary_remediation.csv",
            "results/calendar_later_device_sensitivity.csv",
        ],
        "Full calendar-later primary and device-label sensitivity results.",
    )

    incremental = data["incremental"].copy()
    incremental = incremental.loc[
        incremental["evaluation"].eq("group_holdout")
        & incremental["metric"].isin(
            ["delta_r2_vs_covariates", "delta_rmse_vs_covariates"]
        )
    ].copy()
    incremental["interval_definition"] = (
        "2.5th to 97.5th empirical quantiles across subject-group-held-out splits"
    )
    write_table(
        ctx,
        incremental,
        "source_oos_incremental_performance.csv",
        ["results/calendar_later_incremental_model_summary.csv"],
        "Calendar-later out-of-sample incremental performance over covariates across ten subject-group-held-out splits.",
    )

    counts = data["counts"].copy()
    subset_map = {
        "later_from_2014": "calendar_later_unambiguous",
        "discovery_through_2013": "calendar_discovery_unambiguous",
        "ambiguous_2013_2014_boundary": "calendar_ambiguous_boundary",
    }
    era_detail = era.copy()
    era_detail["subset"] = era_detail["calendar_era"].map(subset_map)
    era_detail = era_detail.merge(counts, on="subset", how="left", validate="one_to_one")
    write_table(
        ctx,
        era_detail,
        "source_calendar_era_partition.csv",
        [
            "results/calendar_era_inference_counts.csv",
            "results/event_component_calendar_counts.csv",
        ],
        "Calendar-era partition with procedure-event counts; ambiguous rows remain count-only.",
    )

    stress_metrics = data["stress_metrics"].copy()
    stress_diff = data["stress_diff"].copy()
    stress_metrics["record_type"] = "absolute_metric"
    stress_diff["record_type"] = "paired_difference"
    stress_table = pd.concat(
        [stress_metrics, stress_diff], ignore_index=True, sort=False
    )
    write_table(
        ctx,
        stress_table,
        "source_time_order_stress.csv",
        [
            "results/cross_order_stress_ensemble_metrics.csv",
            "results/cross_order_stress_differences.csv",
        ],
        "Frozen-forward-head time-order stress metrics and patient-bootstrap differences.",
    )

    seed = data["seed"].copy()
    write_table(
        ctx,
        seed,
        "source_comparator_seed_stability.csv",
        ["results/comparator_seed_summary.csv"],
        "Five-seed comparator stability summary.",
    )


def figure1(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    flow = data["flow"].copy()
    era = data["era"].copy()
    era_overlap = data["era_overlap"].copy()
    overlap_indexed = era_overlap.set_index(["stratum_a", "stratum_b"])
    earlier_later_overlap = int(
        overlap_indexed.loc[("earlier", "later"), "overlapping_patients"]
    )
    if earlier_later_overlap != 5:
        raise RuntimeError(
            "Frozen earlier/later patient-overlap count must equal 5."
        )
    ensure_columns(
        flow,
        ["section", "node_key", "label", "pairs", "patients", "detail"],
        "study_flow_counts.csv",
    )
    if flow["node_key"].duplicated().any():
        duplicated = sorted(
            flow.loc[flow["node_key"].duplicated(), "node_key"].astype(str).unique()
        )
        raise RuntimeError(f"Study-flow node keys are not unique: {duplicated}")
    flow["pairs"] = pd.to_numeric(flow["pairs"], errors="coerce").astype("Int64")
    flow["patients"] = pd.to_numeric(
        flow["patients"], errors="coerce"
    ).astype("Int64")
    indexed_flow = flow.set_index("node_key")
    required_nodes = [
        "development_candidates",
        "reference_total",
        "reference_edema",
        "reference_effusion",
        "clinical_initial",
        "clinical_balance_available",
        "clinical_after_plausibility",
        "calendar_discovery",
        "calendar_ambiguous",
        "calendar_later",
    ]
    missing_nodes = [
        node_key for node_key in required_nodes if node_key not in indexed_flow.index
    ]
    if missing_nodes:
        raise RuntimeError(f"Frozen study-flow nodes missing: {missing_nodes}")

    def row(node_key: str) -> pd.Series:
        return indexed_flow.loc[node_key]

    def pairs(node_key: str) -> int:
        value = row(node_key)["pairs"]
        if pd.isna(value):
            raise RuntimeError(f"Study-flow pairs missing for {node_key}.")
        return int(value)

    def patients(node_key: str) -> int:
        value = row(node_key)["patients"]
        if pd.isna(value):
            raise RuntimeError(f"Study-flow patients missing for {node_key}.")
        return int(value)

    era_indexed = era.set_index("calendar_era")
    era_crosswalk = {
        "calendar_discovery": "discovery_through_2013",
        "calendar_ambiguous": "ambiguous_2013_2014_boundary",
        "calendar_later": "later_from_2014",
    }
    for flow_key, era_key in era_crosswalk.items():
        if era_key not in era_indexed.index:
            raise RuntimeError(f"Calendar-era aggregate missing: {era_key}")
        era_row = era_indexed.loc[era_key]
        if (
            pairs(flow_key) != int(era_row["n"])
            or patients(flow_key) != int(era_row["subjects"])
        ):
            raise RuntimeError(
                f"Study-flow count conflicts with calendar-era aggregate: {flow_key}"
            )

    role_keys = [
        "development_candidates",
        "reference_total",
        "reference_edema",
        "reference_effusion",
        "clinical_initial",
    ]
    clinical_keys = [
        "clinical_initial",
        "clinical_balance_available",
        "clinical_after_plausibility",
        "calendar_discovery",
        "calendar_ambiguous",
        "calendar_later",
    ]
    rule_source = flow.loc[
        flow["node_key"].isin(
            ["calendar_discovery", "calendar_ambiguous", "calendar_later"]
        )
    ].copy()
    rule_source["possible_year_interval_rule"] = rule_source["node_key"].map(
        {
            "calendar_discovery": "latest possible calendar year <= 2013",
            "calendar_ambiguous": (
                "possible calendar-year interval crosses the 2013/2014 boundary"
            ),
            "calendar_later": "earliest possible calendar year >= 2014",
        }
    )
    rule_source["inferential_use"] = rule_source["node_key"].map(
        {
            "calendar_discovery": "adjusted era-stratified comparison",
            "calendar_ambiguous": "count only; excluded from era inference",
            "calendar_later": "primary remediation and sensitivity analyses",
        }
    )
    for stale_name in [
        "Fig1A_calendar_era_partition.csv",
        "Fig1B_calendar_event_counts.csv",
    ]:
        (ctx.source_data_dir / stale_name).unlink(missing_ok=True)
    write_source_data(
        ctx,
        flow.loc[flow["node_key"].isin(role_keys)].copy(),
        "Fig1A_analytical_roles.csv",
        ["results/study_flow_counts.csv"],
        "Nonoverlapping downstream analytical roles and reference-standard target counts.",
    )
    write_source_data(
        ctx,
        flow.loc[flow["node_key"].isin(clinical_keys)].copy(),
        "Fig1B_clinical_filtering.csv",
        [
            "results/study_flow_counts.csv",
            "results/calendar_era_inference_counts.csv",
            "results/calendar_era_patient_overlap_counts.csv",
        ],
        "Clinical-cohort filtering and mutually exclusive pair-level calendar-era groups, with patient-overlap disclosure.",
    )
    write_source_data(
        ctx,
        era_overlap,
        "Fig1B_patient_overlap.csv",
        ["results/calendar_era_patient_overlap_counts.csv"],
        "Patient overlap across pair-exclusive calendar strata.",
    )
    write_source_data(
        ctx,
        rule_source,
        "Fig1C_possible_year_rule.csv",
        [
            "results/study_flow_counts.csv",
            "results/calendar_era_inference_counts.csv",
            "results/calendar_era_patient_overlap_counts.csv",
        ],
        "Possible-year interval definitions and prespecified inferential roles.",
    )

    fig = plt.figure(figsize=(PLOS_WIDTH_IN, 8.20))
    grid = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.10, 1.42, 0.86],
        hspace=0.27,
    )
    ax_a = fig.add_subplot(grid[0])
    ax_b = fig.add_subplot(grid[1])
    ax_c = fig.add_subplot(grid[2])
    for ax in [ax_a, ax_b, ax_c]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    panel_label(ax_a, "A", x=-0.018, y=1.04)
    ax_a.text(
        0.025,
        1.02,
        "Nonoverlapping downstream analytical roles",
        ha="left",
        va="top",
        fontsize=9.7,
        fontweight="bold",
    )
    role_specs = [
        (
            0.02,
            "Development and tuning",
            [
                (
                    f'{pairs("development_candidates"):,} candidate pairs; '
                    f'{patients("development_candidates"):,} patients'
                ),
                "Reference-standard and clinical subjects",
                "excluded from downstream fitting",
            ],
            LIGHT_BLUE,
            BLUE,
        ),
        (
            0.35,
            "Reference standard",
            [
                (
                    f'{pairs("reference_total"):,} pairs; '
                    f'{patients("reference_total"):,} patients'
                ),
                (
                    f'Edema: {pairs("reference_edema"):,} pairs; '
                    f'{patients("reference_edema"):,} patients'
                ),
                (
                    f'Effusion: {pairs("reference_effusion"):,} pairs; '
                    f'{patients("reference_effusion"):,} patients'
                ),
            ],
            LIGHT_ORANGE,
            ORANGE,
        ),
        (
            0.68,
            "Clinical association",
            [
                (
                    f'{pairs("clinical_initial"):,} pairs; '
                    f'{patients("clinical_initial"):,} patients'
                ),
                "First eligible radiograph pair",
                "within each clinical stay",
            ],
            LIGHT_TEAL,
            TEAL,
        ),
    ]
    for x, title, lines, fill, edge in role_specs:
        rounded_box(
            ax_a,
            x,
            0.31,
            0.30,
            0.47,
            title=title,
            lines=lines,
            facecolor=fill,
            edgecolor=edge,
            title_size=8.2,
            body_size=7.2,
        )
    ax_a.text(
        0.50,
        0.115,
        (
            "Analytical roles were mutually exclusive.\n"
            "Evaluation was not independent of encoder pretraining.\n"
            "Reference-standard and clinical subjects were excluded from downstream development and tuning."
        ),
        ha="center",
        va="center",
        fontsize=7.25,
        color=VERMILLION,
        wrap=True,
    )

    panel_label(ax_b, "B", x=-0.018, y=1.04)
    ax_b.text(
        0.025,
        1.02,
        "Clinical-cohort filtering and calendar-era partition",
        ha="left",
        va="top",
        fontsize=9.7,
        fontweight="bold",
    )
    top_specs = [
        (
            0.02,
            "Initial clinical cohort",
            [
                (
                    f'{pairs("clinical_initial"):,} pairs; '
                    f'{patients("clinical_initial"):,} patients'
                )
            ],
            LIGHT_GRAY,
            GRAY,
        ),
        (
            0.36,
            "Corrected balance constructible",
            [f'{pairs("clinical_balance_available"):,} pairs'],
            LIGHT_BLUE,
            BLUE,
        ),
        (
            0.70,
            "After plausibility filters",
            [
                (
                    f'{pairs("clinical_after_plausibility"):,} pairs; '
                    f'{patients("clinical_after_plausibility"):,} patients'
                )
            ],
            LIGHT_TEAL,
            TEAL,
        ),
    ]
    for x, title, lines, fill, edge in top_specs:
        rounded_box(
            ax_b,
            x,
            0.66,
            0.28,
            0.22,
            title=title,
            lines=lines,
            facecolor=fill,
            edgecolor=edge,
            title_size=7.8,
            body_size=7.15,
        )
    arrow(ax_b, (0.30, 0.77), (0.36, 0.77))
    arrow(ax_b, (0.64, 0.77), (0.70, 0.77))

    era_specs = [
        (
            0.02,
            "Earlier, unambiguous",
            "calendar_discovery",
            "Adjusted comparison",
            LIGHT_BLUE,
            BLUE,
        ),
        (
            0.36,
            "Ambiguous boundary",
            "calendar_ambiguous",
            "Count only; no era inference",
            LIGHT_ORANGE,
            ORANGE,
        ),
        (
            0.70,
            "Later, unambiguous",
            "calendar_later",
            "Primary remediation",
            LIGHT_TEAL,
            TEAL,
        ),
    ]
    branch_y = 0.54
    ax_b.plot([0.16, 0.84], [branch_y, branch_y], color=MID, linewidth=0.9)
    arrow(ax_b, (0.84, 0.66), (0.84, branch_y))
    for x, title, node_key, role, fill, edge in era_specs:
        center = x + 0.14
        arrow(ax_b, (center, branch_y), (center, 0.42))
        rounded_box(
            ax_b,
            x,
            0.12,
            0.28,
            0.29,
            title=title,
            lines=[
                f"{pairs(node_key):,} pairs",
                f"{patients(node_key):,} patients",
                role,
            ],
            facecolor=fill,
            edgecolor=edge,
            title_size=7.8,
            body_size=7.05,
        )
    ax_b.text(
        0.50,
        0.035,
        (
            f'{pairs("calendar_ambiguous"):,} boundary-crossing pairs were retained for counting '
            "but excluded from all era-specific inference.\n"
            f"Pair assignments were mutually exclusive; {earlier_later_overlap} patients "
            "contributed eligible pairs to both earlier and later strata."
        ),
        ha="center",
        va="center",
        fontsize=7.25,
        color=VERMILLION,
    )

    panel_label(ax_c, "C", x=-0.018, y=1.04)
    ax_c.text(
        0.025,
        1.02,
        "Possible-year interval rule",
        ha="left",
        va="top",
        fontsize=9.7,
        fontweight="bold",
    )
    left, right, y = 0.07, 0.94, 0.48
    ax_c.plot([left, right], [y, y], color=BLACK, linewidth=1.1)
    minimum_year, maximum_year = 2009, 2019
    for year in range(minimum_year, maximum_year + 1):
        x = left + (year - minimum_year) / (maximum_year - minimum_year) * (right - left)
        ax_c.plot([x, x], [y - 0.035, y + 0.035], color=BLACK, linewidth=0.7)
        ax_c.text(x, y - 0.09, str(year), ha="center", va="top", fontsize=7.1)
    x_2013 = left + (2013 - minimum_year) / (maximum_year - minimum_year) * (right - left)
    x_2014 = left + (2014 - minimum_year) / (maximum_year - minimum_year) * (right - left)
    ax_c.add_patch(
        Rectangle(
            (left, y + 0.12),
            x_2013 - left,
            0.18,
            facecolor=LIGHT_BLUE,
            edgecolor=BLUE,
            linewidth=0.8,
        )
    )
    ax_c.add_patch(
        Rectangle(
            (x_2014, y + 0.12),
            right - x_2014,
            0.18,
            facecolor=LIGHT_TEAL,
            edgecolor=TEAL,
            linewidth=0.8,
        )
    )
    ax_c.add_patch(
        Rectangle(
            (x_2013, y + 0.12),
            x_2014 - x_2013,
            0.18,
            facecolor=LIGHT_ORANGE,
            edgecolor=ORANGE,
            hatch="////",
            linewidth=0.8,
        )
    )
    ax_c.text(
        (left + x_2013) / 2,
        y + 0.21,
        "Latest possible year <=2013",
        ha="center",
        va="center",
        fontsize=7.4,
        color=BLUE,
    )
    ax_c.text(
        (x_2013 + x_2014) / 2,
        y + 0.21,
        "Crosses\nboundary",
        ha="center",
        va="center",
        fontsize=6.7,
        color=BLACK,
    )
    ax_c.text(
        (x_2014 + right) / 2,
        y + 0.21,
        "Earliest possible year >=2014",
        ha="center",
        va="center",
        fontsize=7.4,
        color=TEAL,
    )
    ax_c.text(
        0.50,
        0.055,
        (
            "The deidentified anchor yields a possible calendar-year interval rather than one observed year; "
            "the crossing group is count-only."
        ),
        ha="center",
        va="center",
        fontsize=7.25,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.035, right=0.985, top=0.982, bottom=0.025)
    save_figure(
        ctx,
        fig,
        "Fig1",
        source_files=[
            "Fig1A_analytical_roles.csv",
            "Fig1B_clinical_filtering.csv",
            "Fig1B_patient_overlap.csv",
            "Fig1C_possible_year_rule.csv",
        ],
        panel_descriptions=[
            "Three nonoverlapping downstream analytical roles with explicit encoder-pretraining dependence.",
            "Clinical filtering through the corrected pair-level calendar-era partition, with patient-overlap disclosure.",
            "Possible-year interval rule with explicit ambiguous 2013/2014 boundary.",
        ],
    )


def figure2(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    quality = to_float(
        data["quality"],
        [
            "n",
            "subjects",
            "paired_macro_auroc",
            "paired_macro_auroc_ci_low",
            "paired_macro_auroc_ci_high",
            "current_macro_auroc",
            "current_macro_auroc_ci_low",
            "current_macro_auroc_ci_high",
            "macro_auroc_difference",
            "macro_auroc_difference_ci_low",
            "macro_auroc_difference_ci_high",
        ],
    )
    write_source_data(
        ctx,
        quality,
        "Fig2_expert_label_quality.csv",
        ["results/expert_label_quality_stratified.csv"],
        "Expert performance stratified by target and expert-label quality.",
    )
    order = [
        ("edema", "all"),
        ("pleural_effusion", "all"),
        ("pleural_effusion", "multiple_experts"),
        ("pleural_effusion", "one_expert"),
        ("pleural_effusion", "disagreement"),
    ]
    indexed = quality.set_index(["target", "quality_stratum"])
    selected = indexed.loc[order].reset_index()
    labels = [
        (
            "Edema — all (one expert only)\n"
            f'{int(selected.iloc[0]["n"])} pairs; {int(selected.iloc[0]["subjects"])} patients'
        ),
        (
            "Pleural effusion — all\n"
            f'{int(selected.iloc[1]["n"])} pairs; {int(selected.iloc[1]["subjects"])} patients'
        ),
        (
            "Pleural effusion — multiple experts\n"
            f'{int(selected.iloc[2]["n"])} pairs; {int(selected.iloc[2]["subjects"])} patients'
        ),
        (
            "Pleural effusion — one expert\n"
            f'{int(selected.iloc[3]["n"])} pairs; {int(selected.iloc[3]["subjects"])} patients'
        ),
        (
            "Pleural effusion — label disagreement\n"
            f'{int(selected.iloc[4]["n"])} pairs; {int(selected.iloc[4]["subjects"])} patients'
        ),
    ]
    y = np.arange(len(selected))[::-1]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(PLOS_WIDTH_IN, 4.25),
        sharey=True,
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.18},
    )

    ax = axes[0]
    for i, row in selected.iterrows():
        yy = y[i]
        ax.errorbar(
            row["current_macro_auroc"],
            yy - 0.10,
            xerr=[
                [row["current_macro_auroc"] - row["current_macro_auroc_ci_low"]],
                [row["current_macro_auroc_ci_high"] - row["current_macro_auroc"]],
            ],
            fmt="o",
            color=GRAY,
            ecolor=GRAY,
            capsize=2.5,
            label="Current image only" if i == 0 else None,
            zorder=3,
        )
        ax.errorbar(
            row["paired_macro_auroc"],
            yy + 0.10,
            xerr=[
                [row["paired_macro_auroc"] - row["paired_macro_auroc_ci_low"]],
                [row["paired_macro_auroc_ci_high"] - row["paired_macro_auroc"]],
            ],
            fmt="s",
            color=BLUE,
            ecolor=BLUE,
            capsize=2.5,
            label="Paired radiographs" if i == 0 else None,
            zorder=3,
        )
        ax.plot(
            [row["current_macro_auroc"], row["paired_macro_auroc"]],
            [yy, yy],
            color=GRID,
            linewidth=1.3,
            zorder=1,
        )
    low = np.r_[
        selected["paired_macro_auroc_ci_low"],
        selected["current_macro_auroc_ci_low"],
    ]
    high = np.r_[
        selected["paired_macro_auroc_ci_high"],
        selected["current_macro_auroc_ci_high"],
    ]
    ax.set_xlim(*dynamic_limits(low, high, include=[0.5], clamp=(0, 1)))
    ax.axvline(0.5, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Macro one-vs-rest AUROC")
    ax.set_title("Absolute performance by label-quality stratum", loc="left")
    legend_handles, legend_labels = ax.get_legend_handles_labels()
    clean_axis(ax, "x")
    panel_label(ax, "A", x=-0.13)

    ax = axes[1]
    values = selected["macro_auroc_difference"].to_numpy()
    low = selected["macro_auroc_difference_ci_low"].to_numpy()
    high = selected["macro_auroc_difference_ci_high"].to_numpy()
    ax.errorbar(
        values,
        y,
        xerr=[values - low, high - values],
        fmt="D",
        color=TEAL,
        ecolor=TEAL,
        capsize=2.5,
        zorder=3,
    )
    ax.axvline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xlim(*dynamic_limits(low, high, include=[0], fraction=0.12))
    ax.set_xlabel("Paired minus current-only AUROC")
    ax.set_title("Matched improvement", loc="left")
    ax.tick_params(axis="y", left=False, labelleft=False)
    clean_axis(ax, "x")
    panel_label(ax, "B")
    fig.text(
        0.50,
        0.025,
        "Frozen seed-20260722 study heads; sensitivity analysis distinct from the five-seed ensemble.\n"
        "Points are estimates; bars are patient-clustered bootstrap 95% confidence intervals; all edema labels came from one expert.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=GRAY,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.985),
        ncol=2,
        columnspacing=1.5,
        handletextpad=0.45,
        frameon=False,
    )
    fig.subplots_adjust(left=0.29, right=0.985, top=0.78, bottom=0.19)
    save_figure(
        ctx,
        fig,
        "Fig2",
        source_files=["Fig2_expert_label_quality.csv"],
        panel_descriptions=[
            "Paired and current-only AUROC across label-quality strata.",
            "Patient-bootstrap paired-minus-current AUROC differences.",
        ],
    )


def figure3(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    comparator = data["comparator"].copy()
    comparator = comparator.loc[comparator["metric"].eq("macro_auroc")].copy()
    comparator = to_float(comparator, ["value", "ci_low", "ci_high"])
    write_source_data(
        ctx,
        comparator,
        "Fig3_comparator_macro_auroc.csv",
        ["results/comparator_ensemble_metrics.csv"],
        "Five-seed ensemble macro AUROC for the paired model and all controls.",
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(PLOS_WIDTH_IN, 4.15),
        sharey=True,
        gridspec_kw={"wspace": 0.16},
    )
    y = np.arange(len(MODE_ORDER))[::-1]
    colors = [BLUE, GRAY, SKY, ORANGE, PURPLE, BLACK]
    markers = ["s", "o", "^", "v", "D", "X"]
    for panel, target in enumerate(["edema", "pleural_effusion"]):
        ax = axes[panel]
        indexed = comparator.loc[comparator["target"].eq(target)].set_index("mode")
        part = indexed.loc[MODE_ORDER].reset_index()
        for i, row in part.iterrows():
            ax.errorbar(
                row["value"],
                y[i],
                xerr=[
                    [row["value"] - row["ci_low"]],
                    [row["ci_high"] - row["value"]],
                ],
                fmt=markers[i],
                color=colors[i],
                ecolor=colors[i],
                capsize=2.5,
                zorder=3,
            )
            ax.text(
                row["ci_high"] + 0.012,
                y[i],
                f'{row["value"]:.3f}',
                ha="left",
                va="center",
                fontsize=7.3,
                color=colors[i],
            )
        ax.set_xlim(
            *dynamic_limits(
                part["ci_low"],
                part["ci_high"] + 0.045,
                include=[0.5],
                fraction=0.07,
                clamp=(0, 1),
            )
        )
        ax.axvline(0.5, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xlabel("Macro one-vs-rest AUROC")
        ax.set_title(TARGET_LABELS[target], loc="left")
        ax.set_yticks(y, [MODE_LABELS[value] for value in MODE_ORDER])
        clean_axis(ax, "x")
        panel_label(ax, chr(ord("A") + panel), x=-0.12 if panel == 0 else -0.08)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    fig.text(
        0.50,
        0.025,
        "Horizontal bars are patient-clustered bootstrap 95% confidence intervals. "
        "The retrained reversed-pair head is an information-preservation control, not a directionality test.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.26, right=0.985, top=0.85, bottom=0.17)
    save_figure(
        ctx,
        fig,
        "Fig3",
        source_files=["Fig3_comparator_macro_auroc.csv"],
        panel_descriptions=[
            "Edema paired-model and comparator macro AUROC.",
            "Pleural-effusion paired-model and comparator macro AUROC.",
        ],
    )


def figure4(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    pairdiff = to_float(
        data["pairdiff"],
        [
            "macro_auroc_difference_reference_minus_comparator",
            "ci_low",
            "ci_high",
        ],
    )
    seed = data["seed"].copy()
    seed = seed.loc[seed["metric"].eq("macro_auroc")].copy()
    seed = to_float(seed, ["mean", "minimum", "maximum", "sd"])
    write_source_data(
        ctx,
        pairdiff,
        "Fig4A_comparator_differences.csv",
        ["results/comparator_pairwise_differences.csv"],
        "Patient-bootstrap paired-minus-control macro-AUROC differences.",
    )
    write_source_data(
        ctx,
        seed,
        "Fig4B_seed_stability.csv",
        ["results/comparator_seed_summary.csv"],
        "Mean and observed range of macro AUROC over five random seeds.",
    )
    comparator_order = [
        "current_only",
        "prior_only",
        "shuffled_prior",
        "reversed",
        "metadata",
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(PLOS_WIDTH_IN, 4.65),
        gridspec_kw={"wspace": 0.33},
    )

    ax = axes[0]
    y = np.arange(len(comparator_order))[::-1]
    offsets = {"edema": 0.11, "pleural_effusion": -0.11}
    styles = {
        "edema": (BLUE, "s"),
        "pleural_effusion": (ORANGE, "o"),
    }
    low_all: list[float] = []
    high_all: list[float] = []
    for target in ["edema", "pleural_effusion"]:
        part = (
            pairdiff.loc[pairdiff["target"].eq(target)]
            .set_index("comparator")
            .loc[comparator_order]
            .reset_index()
        )
        color, marker = styles[target]
        values = part["macro_auroc_difference_reference_minus_comparator"].to_numpy()
        low = part["ci_low"].to_numpy()
        high = part["ci_high"].to_numpy()
        low_all.extend(low)
        high_all.extend(high)
        ax.errorbar(
            values,
            y + offsets[target],
            xerr=[values - low, high - values],
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=2.3,
            label=TARGET_LABELS[target],
            zorder=3,
        )
    ax.axvline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xlim(*dynamic_limits(low_all, high_all, include=[0], fraction=0.10))
    ax.set_yticks(y, [MODE_LABELS[value] for value in comparator_order])
    ax.set_xlabel("Paired minus control macro AUROC")
    ax.set_title("Patient-bootstrap control comparisons", loc="left")
    legend_handles, legend_labels = ax.get_legend_handles_labels()
    clean_axis(ax, "x")
    panel_label(ax, "A", x=-0.15)

    ax = axes[1]
    y = np.arange(len(MODE_ORDER))[::-1]
    low_all = []
    high_all = []
    for target in ["edema", "pleural_effusion"]:
        part = (
            seed.loc[seed["target"].eq(target)]
            .set_index("mode")
            .loc[MODE_ORDER]
            .reset_index()
        )
        color, marker = styles[target]
        values = part["mean"].to_numpy()
        low = part["minimum"].to_numpy()
        high = part["maximum"].to_numpy()
        low_all.extend(low)
        high_all.extend(high)
        ax.errorbar(
            values,
            y + offsets[target],
            xerr=[values - low, high - values],
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=2.3,
            label=TARGET_LABELS[target],
            zorder=3,
        )
    ax.axvline(0.5, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xlim(
        *dynamic_limits(
            low_all, high_all, include=[0.5], fraction=0.08, clamp=(0, 1)
        )
    )
    ax.set_yticks(y, [MODE_LABELS[value] for value in MODE_ORDER])
    ax.set_xlabel("Macro AUROC across random seeds")
    ax.set_title("Five-seed stability", loc="left")
    clean_axis(ax, "x")
    panel_label(ax, "B", x=-0.15)
    fig.text(
        0.50,
        0.025,
        "Panel A bars are patient-clustered bootstrap 95% confidence intervals. "
        "Panel B bars are the observed minimum-to-maximum range across five seeds.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=GRAY,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.61, 0.985),
        ncol=2,
        columnspacing=1.5,
        handletextpad=0.45,
        frameon=False,
    )
    fig.subplots_adjust(left=0.23, right=0.985, top=0.79, bottom=0.16)
    save_figure(
        ctx,
        fig,
        "Fig4",
        source_files=[
            "Fig4A_comparator_differences.csv",
            "Fig4B_seed_stability.csv",
        ],
        panel_descriptions=[
            "Paired-minus-control AUROC differences.",
            "Five-seed macro-AUROC mean and observed range.",
        ],
    )


def forest_panel(
    ax: plt.Axes,
    rows: pd.DataFrame,
    labels: Sequence[str],
    *,
    title: str,
    colors: Sequence[str] | None = None,
    x_label: str = "Effect per 0.5 score (mL/kg/h)",
    annotate_n: bool = True,
) -> None:
    rows = to_float(
        rows, ["effect_per_0_5_score", "ci_low", "ci_high", "n", "subjects"]
    )
    y = np.arange(len(rows))[::-1]
    colors = list(colors) if colors is not None else [BLUE] * len(rows)
    for i, (_, row) in enumerate(rows.iterrows()):
        ax.errorbar(
            row["effect_per_0_5_score"],
            y[i],
            xerr=[
                [row["effect_per_0_5_score"] - row["ci_low"]],
                [row["ci_high"] - row["effect_per_0_5_score"]],
            ],
            fmt="s" if i == 0 else "o",
            color=colors[i],
            ecolor=colors[i],
            capsize=2.4,
            zorder=3,
        )
        if annotate_n:
            ax.text(
                0.99,
                y[i] + 0.18,
                f'n={int(row["n"]):,}; {int(row["subjects"]):,} patients',
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.8,
                color=GRAY,
            )
    ax.axvline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xlim(
        *dynamic_limits(
            rows["ci_low"], rows["ci_high"], include=[0], fraction=0.12
        )
    )
    ax.set_yticks(y, labels)
    ax.set_xlabel(x_label)
    ax.set_title(title, loc="left", fontsize=8.8)
    clean_axis(ax, "x")


def figure5(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    primary = data["primary"].copy()
    device = data["device"].copy()
    primary_source = primary.copy()
    nonurine_mask = primary_source["analysis"].eq(
        "calendar_later_nonurine_output_component"
    )
    primary_source.loc[nonurine_mask, "analysis"] = (
        "calendar_later_nonurine_output_component"
    )
    primary_source.loc[nonurine_mask, "analysis_tier"] = "component_diagnostic"
    write_source_data(
        ctx,
        primary_source,
        "Fig5A_B_calendar_later_remediation.csv",
        ["results/calendar_later_primary_remediation.csv"],
        "Calendar-later primary, earlier adjusted comparison, missing-data, exclusion, and outcome-component analyses; presentation labels use neutral component terminology.",
    )
    write_source_data(
        ctx,
        device,
        "Fig5C_calendar_later_device_sensitivity.csv",
        ["results/calendar_later_device_sensitivity.csv"],
        "Calendar-later device-label complete, strict-stable, and missing strata.",
    )
    indexed = primary.set_index("analysis")
    a_order = [
        "calendar_later_adjusted_primary",
        "calendar_discovery_adjusted_replication",
        "calendar_later_unadjusted_primary",
        "calendar_later_complete_case",
        "calendar_later_multiple_imputation",
    ]
    b_order = [
        "calendar_later_exclude_rrt_thoracic_chest_tube",
        "calendar_later_net_urine_only",
        "calendar_later_exact_official_urine_output",
        "calendar_later_nonurine_output_component",
    ]
    for name in [*a_order, *b_order]:
        if name not in indexed.index:
            raise RuntimeError(f"Figure 5 row missing: {name}")
    a = indexed.loc[a_order].reset_index()
    b = indexed.loc[b_order].reset_index()
    d_indexed = device.set_index("analysis")
    d_order = [
        "calendar_later_device_labels_complete",
        "calendar_later_strict_stable_device",
        "calendar_later_device_label_missing",
    ]
    missing = [name for name in d_order if name not in d_indexed.index]
    if missing:
        raise RuntimeError(f"Figure 5 device rows missing: {missing}")
    d = d_indexed.loc[d_order].reset_index()

    fig = plt.figure(figsize=(PLOS_WIDTH_IN, 7.00))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.15, 0.92],
        width_ratios=[1.08, 0.92],
        hspace=0.47,
        wspace=0.48,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    forest_panel(
        ax_a,
        a,
        [
            f'Later adjusted\nn={int(a.iloc[0]["n"]):,}; {int(a.iloc[0]["subjects"]):,} patients',
            f'Earlier adjusted comparison\nn={int(a.iloc[1]["n"]):,}; {int(a.iloc[1]["subjects"]):,} patients',
            f'Later unadjusted\nn={int(a.iloc[2]["n"]):,}; {int(a.iloc[2]["subjects"]):,} patients',
            f'Later complete case\nn={int(a.iloc[3]["n"]):,}; {int(a.iloc[3]["subjects"]):,} patients',
            f'Later multiple imputation\nn={int(a.iloc[4]["n"]):,}; {int(a.iloc[4]["subjects"]):,} patients',
        ],
        title="Calendar-era primary and\nmissing-data analyses",
        colors=[BLUE, TEAL, SKY, ORANGE, PURPLE],
        annotate_n=False,
    )
    panel_label(ax_a, "A", x=-0.18)
    forest_panel(
        ax_b,
        b,
        [
            f'Exclude RRT/drain/chest tube\nn={int(b.iloc[0]["n"]):,}; {int(b.iloc[0]["subjects"]):,} patients',
            f'Urine-only net balance\nn={int(b.iloc[1]["n"]):,}; {int(b.iloc[1]["subjects"]):,} patients',
            f'Official net urine output\nn={int(b.iloc[2]["n"]):,}; {int(b.iloc[2]["subjects"]):,} patients',
            f'Nonurine output\nn={int(b.iloc[3]["n"]):,}; {int(b.iloc[3]["subjects"]):,} patients',
        ],
        title="Procedure exclusion and\nendpoint components",
        colors=[TEAL, BLUE, ORANGE, GRAY],
        annotate_n=False,
    )
    panel_label(ax_b, "B", x=-0.19)
    forest_panel(
        ax_c,
        d,
        [
            f'Device labels complete\nn={int(d.iloc[0]["n"]):,}; {int(d.iloc[0]["subjects"]):,} patients',
            (
                "Strict stable device (observed and exactly equal)\n"
                f'n={int(d.iloc[1]["n"]):,}; {int(d.iloc[1]["subjects"]):,} patients'
            ),
            (
                "At least one device label missing\n"
                f'n={int(d.iloc[2]["n"]):,}; {int(d.iloc[2]["subjects"]):,} patients'
            ),
        ],
        title="Calendar-later device-label sensitivity (post hoc, same estimand)",
        colors=[BLUE, TEAL, ORANGE],
        annotate_n=False,
    )
    panel_label(ax_c, "C", x=-0.09)
    fig.text(
        0.50,
        0.016,
        "Points are adjusted or specified sensitivity estimates; horizontal bars are 95% confidence intervals. "
        "Negative net-balance effects indicate greater decongestion, whereas positive output effects indicate greater recorded output.\n"
        "Strict-stable classification used observed labels only; missing labels were never filled or treated as zero.",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color=GRAY,
        linespacing=1.35,
    )
    fig.subplots_adjust(left=0.27, right=0.985, top=0.91, bottom=0.13)
    save_figure(
        ctx,
        fig,
        "Fig5",
        source_files=[
            "Fig5A_B_calendar_later_remediation.csv",
            "Fig5C_calendar_later_device_sensitivity.csv",
        ],
        panel_descriptions=[
            "Calendar-era primary, earlier adjusted comparison, complete-case, and imputation estimates.",
            "Combined procedure exclusion and exact output-component estimates.",
            "Calendar-later device-label complete, strict-stable, and missing strata.",
        ],
    )


def figure6(ctx: BuildContext, data: dict[str, pd.DataFrame]) -> None:
    quartiles = to_float(
        data["quartiles"],
        [
            "lower_cutpoint",
            "upper_cutpoint",
            "n",
            "subjects",
            "net_balance_median",
            "net_balance_q1",
            "net_balance_q3",
        ],
    )
    spline = to_float(
        data["spline"],
        [
            "n",
            "subjects",
            "nonlinear_basis_df",
            "nonlinearity_wald_chi2",
            "nonlinearity_p_value",
            "overall_score_df",
            "overall_score_wald_chi2",
            "overall_score_p_value",
        ],
    )
    incremental = data["incremental"].copy()
    incremental = incremental.loc[
        incremental["evaluation"].eq("group_holdout")
        & incremental["metric"].eq("delta_r2_vs_covariates")
        & incremental["model"].isin(
            [
                "covariates_plus_paired",
                "covariates_plus_current",
                "covariates_plus_both",
            ]
        )
    ].copy()
    incremental = to_float(
        incremental,
        [
            "mean",
            "empirical_q025",
            "empirical_q975",
            "n_splits",
            "n_pairs",
            "subjects",
        ],
    )
    stress = data["stress_metrics"].copy()
    stress = stress.loc[
        stress["metric"].eq("macro_auroc")
        & stress["condition"].isin(
            [
                "forward_original",
                "forward_head_on_reversed_keep_labels",
                "forward_head_on_reversed_invert_labels",
            ]
        )
    ].copy()
    stress = to_float(stress, ["value", "ci_low", "ci_high"])
    stress_diff = data["stress_diff"].copy()

    write_source_data(
        ctx,
        quartiles,
        "Fig6A_score_quartiles.csv",
        ["results/calendar_later_score_quartiles.csv"],
        "Calendar-later net-balance distribution by score quartile.",
    )
    write_source_data(
        ctx,
        spline,
        "Fig6B_spline_test.csv",
        ["results/calendar_later_spline_test.csv"],
        "Restricted cubic spline knots and overall/nonlinearity Wald tests.",
    )
    write_source_data(
        ctx,
        incremental,
        "Fig6C_oos_incremental_r2.csv",
        ["results/calendar_later_incremental_model_summary.csv"],
        "Calendar-later out-of-sample delta R-squared across subject-group-held-out splits.",
    )
    write_source_data(
        ctx,
        data["incremental_detail"],
        "Fig6C_oos_incremental_split_metrics.csv",
        ["results/calendar_later_incremental_model_performance.csv"],
        "Split-level calendar-later out-of-sample metrics underlying the empirical percentile ranges.",
    )
    write_source_data(
        ctx,
        stress,
        "Fig6D_time_order_stress_metrics.csv",
        ["results/cross_order_stress_ensemble_metrics.csv"],
        "Frozen-forward-head time-order stress macro AUROC.",
    )
    write_source_data(
        ctx,
        stress_diff,
        "Fig6D_time_order_stress_differences.csv",
        ["results/cross_order_stress_differences.csv"],
        "Patient-bootstrap differences for the frozen-forward-head order stress.",
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(PLOS_WIDTH_IN, 6.65),
        gridspec_kw={"hspace": 0.50, "wspace": 0.36},
    )
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    x = np.arange(1, 5)
    median = quartiles["net_balance_median"].to_numpy()
    low = quartiles["net_balance_q1"].to_numpy()
    high = quartiles["net_balance_q3"].to_numpy()
    ax_a.errorbar(
        x,
        median,
        yerr=[median - low, high - median],
        fmt="o-",
        color=BLUE,
        ecolor=BLUE,
        capsize=3,
        zorder=3,
    )
    ax_a.axhline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax_a.set_xticks(
        x,
        [
            f'Q{i}\nn={int(row["n"])}'
            for i, (_, row) in enumerate(quartiles.iterrows(), start=1)
        ],
    )
    ax_a.set_ylim(
        *dynamic_limits(low, high, include=[0], fraction=0.10, minimum_span=0.4)
    )
    ax_a.set_xlabel("Paired-score quartile")
    ax_a.set_ylabel("Corrected net balance (mL/kg/h)")
    ax_a.set_title("Calendar-later score quartiles", loc="left")
    clean_axis(ax_a, "y")
    panel_label(ax_a, "A", x=-0.17)
    spline_row = spline.iloc[0]
    knots = np.asarray([float(value) for value in str(spline_row["knots"]).split("|")])
    score_low = float(quartiles["lower_cutpoint"].min())
    score_high = float(quartiles["upper_cutpoint"].max())
    ax_b.set_xlim(
        *dynamic_limits(
            [score_low, *knots], [score_high, *knots], fraction=0.06
        )
    )
    ax_b.set_ylim(-0.2, 1.0)
    ax_b.plot([score_low, score_high], [0.42, 0.42], color=BLACK, linewidth=1.2)
    for i, knot in enumerate(knots):
        ax_b.plot([knot, knot], [0.30, 0.72], color=PURPLE, linewidth=1.0)
        ax_b.scatter(knot, 0.42, marker="D", s=27, color=PURPLE, zorder=3)
        ax_b.text(
            knot,
            0.77,
            f"{[5, 35, 65, 95][i]}th\n{knot:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=PURPLE,
        )
    ax_b.text(
        0.02,
        0.10,
        (
            f'Overall score: Wald chi-square({int(spline_row["overall_score_df"])})='
            f'{spline_row["overall_score_wald_chi2"]:.2f}, '
            f'P={spline_row["overall_score_p_value"]:.2g}\n'
            f'Nonlinearity: Wald chi-square({int(spline_row["nonlinear_basis_df"])})='
            f'{spline_row["nonlinearity_wald_chi2"]:.2f}, '
            f'P={spline_row["nonlinearity_p_value"]:.3f}'
        ),
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=BLACK,
        linespacing=1.35,
    )
    ax_b.set_xlabel("Paired score")
    ax_b.set_yticks([])
    ax_b.set_title("Restricted cubic spline specification", loc="left")
    ax_b.spines["left"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["top"].set_visible(False)
    panel_label(ax_b, "B", x=-0.09)

    model_order = [
        "covariates_plus_paired",
        "covariates_plus_current",
        "covariates_plus_both",
    ]
    model_labels = [
        "Covariates + paired score",
        "Covariates + current-only score",
        "Covariates + both scores",
    ]
    indexed_incremental = incremental.set_index("model").loc[model_order]
    split_count = int(indexed_incremental["n_splits"].max())
    oos_pairs = int(indexed_incremental["n_pairs"].max())
    oos_subjects = int(indexed_incremental["subjects"].max())
    y = np.arange(3)[::-1]
    values = indexed_incremental["mean"].to_numpy()
    low = indexed_incremental["empirical_q025"].to_numpy()
    high = indexed_incremental["empirical_q975"].to_numpy()
    ax_c.errorbar(
        values,
        y,
        xerr=[values - low, high - values],
        fmt="s",
        color=TEAL,
        ecolor=TEAL,
        capsize=3,
        zorder=3,
    )
    ax_c.axvline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax_c.set_xlim(*dynamic_limits(low, high, include=[0], fraction=0.12))
    ax_c.set_yticks(y, model_labels)
    ax_c.set_xlabel("Delta R-squared vs covariates")
    ax_c.set_title("Calendar-later out-of-sample increment", loc="left")
    clean_axis(ax_c, "x")
    panel_label(ax_c, "C", x=-0.17)

    condition_order = [
        "forward_original",
        "forward_head_on_reversed_keep_labels",
        "forward_head_on_reversed_invert_labels",
    ]
    condition_labels = [
        "Forward",
        "Reversed,\nkeep labels",
        "Reversed,\ninvert labels",
    ]
    styles = {
        "edema": (BLUE, "s", -0.06),
        "pleural_effusion": (ORANGE, "o", 0.06),
    }
    all_low: list[float] = []
    all_high: list[float] = []
    final_stress_values: dict[str, float] = {}
    for target in ["edema", "pleural_effusion"]:
        part = (
            stress.loc[stress["target"].eq(target)]
            .set_index("condition")
            .loc[condition_order]
            .reset_index()
        )
        color, marker, offset = styles[target]
        xx = np.arange(3) + offset
        values = part["value"].to_numpy()
        low = part["ci_low"].to_numpy()
        high = part["ci_high"].to_numpy()
        all_low.extend(low)
        all_high.extend(high)
        final_stress_values[target] = float(values[-1])
        ax_d.plot(xx, values, color=color, linewidth=1.0, zorder=2)
        ax_d.errorbar(
            xx,
            values,
            yerr=[values - low, high - values],
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=2.5,
            zorder=3,
        )
    ax_d.axhline(0.5, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax_d.set_ylim(
        *dynamic_limits(
            all_low, all_high, include=[0.5], fraction=0.08, clamp=(0, 1)
        )
    )
    ax_d.set_xticks(np.arange(3), condition_labels)
    ax_d.set_xlim(-0.20, 2.48)
    ax_d.set_ylabel("Macro one-vs-rest AUROC")
    ax_d.set_title("Frozen-forward-head order stress", loc="left")
    clean_axis(ax_d, "y")
    panel_label(ax_d, "D", x=-0.15)
    for target in ["edema", "pleural_effusion"]:
        color, _, offset = styles[target]
        ax_d.text(
            2.14 + offset,
            final_stress_values[target],
            TARGET_LABELS[target],
            ha="left",
            va="center",
            fontsize=7.0,
            color=color,
        )
    ax_d.text(
        0.50,
        0.98,
        "Keep-label reversal collapses performance;\nlabel inversion restores it.",
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        color=VERMILLION,
    )
    fig.text(
        0.50,
        0.018,
        "Panel A shows medians and interquartile ranges. Panel C uses "
        f"{oos_pairs:,} pairs ({oos_subjects:,} patients); bars are the 2.5th–97.5th empirical quantiles across "
        f"{split_count} subject-group-held-out splits, not confidence intervals.\n"
        "Panel D bars are patient-clustered bootstrap 95% confidence intervals.",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=GRAY,
        linespacing=1.30,
    )
    fig.subplots_adjust(left=0.20, right=0.985, top=0.94, bottom=0.12)
    save_figure(
        ctx,
        fig,
        "Fig6",
        source_files=[
            "Fig6A_score_quartiles.csv",
            "Fig6B_spline_test.csv",
            "Fig6C_oos_incremental_r2.csv",
            "Fig6C_oos_incremental_split_metrics.csv",
            "Fig6D_time_order_stress_metrics.csv",
            "Fig6D_time_order_stress_differences.csv",
        ],
        panel_descriptions=[
            "Calendar-later net balance median and IQR by score quartile.",
            "Restricted cubic spline knots and Wald test summary.",
            (
                "Calendar-later out-of-sample incremental delta R-squared across "
                f"{split_count} subject-group splits ({oos_pairs} pairs; "
                f"{oos_subjects} patients)."
            ),
            "Frozen-forward-head time-order stress with keep-label and inverted-label reversal.",
        ],
    )


def build_contact_sheet(ctx: BuildContext) -> Path:
    images: list[tuple[str, Image.Image]] = []
    for number in range(1, 7):
        path = ctx.figures_dir / f"Fig{number}.png"
        with Image.open(path) as image:
            images.append((f"Fig {number}", image.convert("RGB").copy()))
    thumb_width = 1_250
    caption_height = 56
    gap = 28
    rows: list[tuple[str, Image.Image]] = []
    for label, image in images:
        height = max(1, round(image.height * thumb_width / image.width))
        rows.append((label, image.resize((thumb_width, height), Image.Resampling.LANCZOS)))
    width = thumb_width + 2 * gap
    height = gap + sum(image.height + caption_height + gap for _, image in rows)
    sheet = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arialbd.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    y = gap
    for label, image in rows:
        draw.text((gap, y), label, fill=BLACK, font=font)
        y += caption_height
        sheet.paste(image, (gap, y))
        y += image.height + gap
    path = ctx.qa_dir / "plos_figures_v8_contact_sheet.png"
    sheet.save(path, format="PNG", optimize=True)
    return path


def write_manifests(ctx: BuildContext, contact_sheet: Path) -> Path:
    source_manifest = pd.DataFrame(ctx.source_records)
    source_manifest_path = ctx.source_data_dir / "source_data_manifest.csv"
    source_manifest.to_csv(
        source_manifest_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    table_manifest = pd.DataFrame(ctx.table_records)
    table_manifest_path = ctx.tables_dir / "tables_manifest.csv"
    table_manifest.to_csv(
        table_manifest_path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    expected_sources = {
        "results/study_flow_counts.csv",
        "results/calendar_era_inference_counts.csv",
        "results/calendar_era_patient_overlap_counts.csv",
        "results/calendar_later_device_sensitivity.csv",
        "results/calendar_later_characteristics.csv",
        "results/calendar_later_primary_remediation.csv",
        "results/calendar_later_score_quartiles.csv",
        "results/calendar_later_spline_test.csv",
        "results/comparator_ensemble_metrics.csv",
        "results/comparator_pairwise_differences.csv",
        "results/comparator_seed_summary.csv",
        "results/cross_order_stress_differences.csv",
        "results/cross_order_stress_ensemble_metrics.csv",
        "results/event_component_calendar_counts.csv",
        "results/expert_label_quality_stratified.csv",
        "results/calendar_later_incremental_model_performance.csv",
        "results/calendar_later_incremental_model_summary.csv",
    }
    findings: list[str] = []
    if len(ctx.figure_records) != 6:
        findings.append("figure_count_not_six")
    for record in ctx.figure_records:
        if record["status"] != "PASS":
            findings.extend(
                f'{record["figure"]}:{finding}'
                for finding in record.get("findings", [])
            )
    if ctx.used_frozen_sources != expected_sources:
        findings.append(
            "frozen_source_set_mismatch:"
            f'expected={sorted(expected_sources)}:actual={sorted(ctx.used_frozen_sources)}'
        )
    if len(ctx.table_records) < 9:
        findings.append("aggregate_table_count_below_nine")
    if len(ctx.source_records) < 6:
        findings.append("figure_source_data_count_below_six")
    if not source_manifest_path.is_file() or not table_manifest_path.is_file():
        findings.append("output_manifest_missing")

    manifest_files = ctx.manifest.get("files", {})
    used_hashes = {
        name: manifest_files[name] for name in sorted(ctx.used_frozen_sources)
    }
    audit = {
        "schema_version": 1,
        "status": "PASS" if not findings else "FAIL",
        "build_id": ctx.config.build_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "journal": "PLOS Digital Health",
        "official_figure_requirements_checked": {
            "source": "https://journals.plos.org/digitalhealth/s/submit-now",
            "required_upload_format": "TIFF or EPS",
            "required_resolution_ppi": "300-600",
            "maximum_upload_bytes": ctx.max_upload_bytes,
            "applied": "RGB LZW TIFF at 600 dpi; vector PDF and 300-dpi PNG companions",
        },
        "frozen_remediation": {
            "manifest": project_relative(
                ctx, ctx.config.path("remediation_manifest")
            ),
            "manifest_sha256": ctx.manifest_sha256,
            "generated_at_utc": ctx.manifest.get("generated_at_utc"),
            "source_commit": ctx.manifest.get("source_commit"),
            "declared_file_count": len(manifest_files),
            "all_declared_hashes_verified_before_build": True,
            "used_aggregate_files": used_hashes,
        },
        "scope_boundaries": {
            "patient_level_data_read": False,
            "radiograph_pixels_read": False,
            "manuscript_sources_modified": False,
            "ambiguous_calendar_boundary_used_for_inference": False,
            "strict_device_missing_values_filled_or_treated_as_zero": False,
            "oos_interval_definition": (
                "2.5th and 97.5th empirical quantiles across ten "
                "subject-group-held-out splits"
            ),
        },
        "tables": ctx.table_records,
        "table_manifest": {
            "file": project_relative(ctx, table_manifest_path),
            "sha256": sha256(table_manifest_path),
        },
        "figure_source_data": ctx.source_records,
        "source_data_manifest": {
            "file": project_relative(ctx, source_manifest_path),
            "sha256": sha256(source_manifest_path),
        },
        "figures": ctx.figure_records,
        "contact_sheet": {
            "file": project_relative(ctx, contact_sheet),
            "sha256": sha256(contact_sheet),
            "visual_review_status": "PENDING_INDEPENDENT_REVIEW",
        },
        "findings": findings,
    }
    audit_path = ctx.qa_dir / "plos_tables_figures_v8_audit.json"
    write_json_lf(audit_path, audit)
    if findings:
        raise RuntimeError(
            "PLOS v8 table/figure audit failed: " + "; ".join(findings)
        )
    return audit_path


def load_all_data(ctx: BuildContext) -> dict[str, pd.DataFrame]:
    files = {
        "flow": "study_flow_counts.csv",
        "era": "calendar_era_inference_counts.csv",
        "era_overlap": "calendar_era_patient_overlap_counts.csv",
        "characteristics": "calendar_later_characteristics.csv",
        "counts": "event_component_calendar_counts.csv",
        "quality": "expert_label_quality_stratified.csv",
        "comparator": "comparator_ensemble_metrics.csv",
        "pairdiff": "comparator_pairwise_differences.csv",
        "seed": "comparator_seed_summary.csv",
        "primary": "calendar_later_primary_remediation.csv",
        "device": "calendar_later_device_sensitivity.csv",
        "quartiles": "calendar_later_score_quartiles.csv",
        "spline": "calendar_later_spline_test.csv",
        "incremental": "calendar_later_incremental_model_summary.csv",
        "incremental_detail": "calendar_later_incremental_model_performance.csv",
        "stress_metrics": "cross_order_stress_ensemble_metrics.csv",
        "stress_diff": "cross_order_stress_differences.csv",
    }
    data = {key: frozen_csv(ctx, name) for key, name in files.items()}
    ensure_columns(
        data["era"],
        ["calendar_era", "n", "subjects", "inferential_use"],
        files["era"],
    )
    ensure_columns(
        data["era_overlap"],
        ["stratum_a", "stratum_b", "overlapping_patients", "interpretation"],
        files["era_overlap"],
    )
    ensure_columns(
        data["characteristics"],
        [
            "Characteristic",
            "Later-period value",
            "Missing, n (%)",
            "Definition or denominator",
        ],
        files["characteristics"],
    )
    ensure_columns(
        data["device"],
        [
            "analysis",
            "n",
            "subjects",
            "effect_per_0_5_score",
            "ci_low",
            "ci_high",
            "device_subset_definition",
        ],
        files["device"],
    )
    ensure_columns(
        data["primary"],
        [
            "analysis",
            "outcome",
            "n",
            "subjects",
            "effect_per_0_5_score",
            "ci_low",
            "ci_high",
            "analysis_tier",
        ],
        files["primary"],
    )
    ensure_columns(
        data["incremental"],
        [
            "cohort",
            "n_pairs",
            "subjects",
            "evaluation",
            "model",
            "metric",
            "n_splits",
            "mean",
            "empirical_q025",
            "empirical_q975",
            "range_type",
        ],
        files["incremental"],
    )
    ensure_columns(
        data["incremental_detail"],
        [
            "cohort",
            "evaluation",
            "split",
            "model",
            "cohort_n_pairs",
            "cohort_subjects",
            "subject_overlap",
            "loop_dose_transform",
            "delta_r2_vs_covariates",
        ],
        files["incremental_detail"],
    )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build frozen-aggregate PLOS v8 tables and six figures."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    configure_style()
    config = load_build_config(args.config)
    ctx = make_context(config)
    prepare_output_dirs(ctx)
    data = load_all_data(ctx)
    build_tables(ctx, data)
    figure1(ctx, data)
    figure2(ctx, data)
    figure3(ctx, data)
    figure4(ctx, data)
    figure5(ctx, data)
    figure6(ctx, data)
    contact_sheet = build_contact_sheet(ctx)
    audit_path = write_manifests(ctx, contact_sheet)
    print(
        json.dumps(
            {
                "status": "PASS",
                "build_id": config.build_id,
                "remediation_manifest_sha256": ctx.manifest_sha256,
                "tables": len(ctx.table_records),
                "figures": len(ctx.figure_records),
                "source_data_files": len(ctx.source_records),
                "audit": project_relative(ctx, audit_path),
                "contact_sheet": project_relative(ctx, contact_sheet),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
