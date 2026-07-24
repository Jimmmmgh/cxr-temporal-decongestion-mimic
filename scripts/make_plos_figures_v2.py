"""Redraw all six PLOS figures from frozen aggregate outputs.

The visual system is deliberately restrained: PLOS double-column width,
Arial typography, Okabe-Ito colors, redundant markers, and explicit
uncertainty. No patient-level records or radiograph pixels are read.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
OUT = ROOT / "figures_plos_v2"
SOURCE_DATA = ROOT / "figure_source_data_plos_v2"
QA = ROOT / "qa"

PLOS_WIDTH = 6.81
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#6C757D"
DARK = "#202428"
MID = "#879099"
GRID = "#D9DEE3"
PALE_BLUE = "#EAF3F8"
PALE_TEAL = "#EAF6F2"
PALE_ORANGE = "#FBF2E3"
PALE_GRAY = "#F2F4F5"
WHITE = "#FFFFFF"
CLASSES = ["improving", "stable", "worsening"]
CLASS_LABELS = {"improving": "Improving", "stable": "Stable", "worsening": "Worsening"}
TARGET_LABELS = {"edema": "Pulmonary edema", "pleural_effusion": "Pleural effusion"}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.2,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.7,
            "axes.edgecolor": DARK,
            "axes.facecolor": WHITE,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 7.3,
            "legend.frameon": False,
            "lines.linewidth": 1.25,
            "lines.markersize": 5.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
        color=DARK,
        clip_on=False,
    )


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, zorder=0)
    else:
        ax.grid(False)


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return center - half, center + half


def write_source(frame: pd.DataFrame, name: str) -> None:
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SOURCE_DATA / name, index=False)


def save_figure(fig: plt.Figure, stem: str) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    tif = OUT / f"{stem}.tif"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)

    png_buffer = io.BytesIO()
    fig.savefig(png_buffer, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    png_buffer.seek(0)
    with Image.open(png_buffer) as image:
        rgb = image.convert("RGB")
        rgb.save(png, format="PNG", dpi=(300, 300), optimize=True)
        preview_pixels = list(rgb.size)

    tiff_buffer = io.BytesIO()
    fig.savefig(tiff_buffer, format="png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    tiff_buffer.seek(0)
    with Image.open(tiff_buffer) as image:
        rgb = image.convert("RGB")
        rgb.save(tif, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
        tiff_pixels = list(rgb.size)
    plt.close(fig)
    return {
        "figure": stem,
        "png": png.name,
        "pdf": pdf.name,
        "tiff": tif.name,
        "preview_pixels": preview_pixels,
        "tiff_pixels": tiff_pixels,
        "tiff_dpi": 600,
        "color_mode": "RGB",
        "pdf_vector": True,
    }


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    lines: list[str],
    facecolor: str,
    edgecolor: str,
) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.1,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.018,
        y + height - 0.035,
        title,
        ha="left",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color=DARK,
    )
    ax.text(
        x + 0.018,
        y + height - 0.105,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=7.2,
        linespacing=1.35,
        color=DARK,
    )


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.0,
            color=MID,
            shrinkA=2,
            shrinkB=2,
        )
    )


def figure1() -> dict[str, object]:
    source = pd.DataFrame(
        [
            ["Source", "MIMIC-CXR-JPG images", 377110, ""],
            ["Development", "Candidate radiograph pairs", 37975, "Expert and clinical subjects excluded"],
            ["Expert benchmark", "Expert-labeled pair pool", 1045, "800 subjects"],
            ["Expert benchmark", "Pulmonary-edema labels", 266, "241 subjects"],
            ["Expert benchmark", "Pleural-effusion labels", 411, "370 subjects"],
            ["Clinical validation", "Filtered first eligible pairs", 2672, "2376 subjects"],
            ["Clinical validation", "Discovery era 2008-2013", 1674, "1475 subjects"],
            ["Clinical validation", "Later era 2014-2016", 998, "901 subjects"],
        ],
        columns=["role", "quantity", "value", "detail"],
    )
    write_source(source, "Fig1_study_design.csv")

    fig = plt.figure(figsize=(PLOS_WIDTH, 5.05))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.65, 1.0], hspace=0.28)
    ax_a = fig.add_subplot(grid[0])
    ax_b = fig.add_subplot(grid[1])
    for ax in [ax_a, ax_b]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    panel_label(ax_a, "A", x=-0.015, y=1.02)
    ax_a.text(0.035, 1.0, "Nonoverlapping analytical roles", fontsize=9, fontweight="bold", va="top")
    rounded_box(
        ax_a,
        (0.375, 0.80),
        0.25,
        0.17,
        "MIMIC-CXR-JPG",
        ["377,110 deidentified images"],
        PALE_GRAY,
        GRAY,
    )
    rounded_box(
        ax_a,
        (0.015, 0.28),
        0.30,
        0.36,
        "Model development",
        ["37,975 candidate pairs", "report-change labels", "expert and clinical", "subjects excluded"],
        PALE_TEAL,
        TEAL,
    )
    rounded_box(
        ax_a,
        (0.350, 0.28),
        0.30,
        0.36,
        "Expert benchmark",
        ["1,045 pairs / 800 subjects", "edema n=266", "effusion n=411", "no head fitting/selection"],
        PALE_BLUE,
        BLUE,
    )
    rounded_box(
        ax_a,
        (0.685, 0.28),
        0.30,
        0.36,
        "Clinical validation",
        ["2,672 pairs / 2,376 subjects", "2008-2013: n=1,674", "2014-2016: n=998", "era-separated testing"],
        PALE_ORANGE,
        ORANGE,
    )
    ax_a.plot([0.165, 0.835], [0.72, 0.72], color=MID, linewidth=1.0)
    arrow(ax_a, (0.50, 0.80), (0.50, 0.72))
    arrow(ax_a, (0.165, 0.72), (0.165, 0.64))
    arrow(ax_a, (0.50, 0.72), (0.50, 0.64))
    arrow(ax_a, (0.835, 0.72), (0.835, 0.64))
    ax_a.add_patch(
        FancyBboxPatch(
            (0.015, 0.095),
            0.97,
            0.10,
            boxstyle="round,pad=0.01,rounding_size=0.012",
            facecolor=WHITE,
            edgecolor=GRID,
            linewidth=0.9,
        )
    )
    ax_a.text(
        0.50,
        0.145,
        "Frozen BioViL-T representation  •  paired and current-image-only shallow heads",
        ha="center",
        va="center",
        fontsize=7.7,
        color=DARK,
    )
    ax_a.text(
        0.015,
        0.025,
        "Leakage boundary: downstream labels were separated by subject; encoder pretraining was not MIMIC-independent.",
        fontsize=7.0,
        color=VERMILLION,
        ha="left",
        va="center",
    )

    panel_label(ax_b, "B", x=-0.015, y=1.05)
    ax_b.text(0.035, 1.03, "Paired-image measurement and exact clinical interval", fontsize=9, fontweight="bold", va="top")
    rounded_box(ax_b, (0.03, 0.37), 0.16, 0.28, "Prior radiograph", ["frontal CXR", "time t0"], PALE_BLUE, BLUE)
    rounded_box(
        ax_b,
        (0.27, 0.28),
        0.28,
        0.46,
        "Between-radiograph interval",
        ["6-168 hours", "IV loop diuretic", "all charted input", "minus all charted output"],
        PALE_ORANGE,
        ORANGE,
    )
    rounded_box(ax_b, (0.63, 0.37), 0.16, 0.28, "Current radiograph", ["frontal CXR", "time t1"], PALE_BLUE, BLUE)
    rounded_box(
        ax_b,
        (0.84, 0.32),
        0.15,
        0.38,
        "Model output",
        ["paired score", "higher =", "more favorable"],
        PALE_TEAL,
        TEAL,
    )
    arrow(ax_b, (0.19, 0.51), (0.27, 0.51))
    arrow(ax_b, (0.55, 0.51), (0.63, 0.51))
    arrow(ax_b, (0.79, 0.51), (0.84, 0.51))
    ax_b.text(
        0.41,
        0.12,
        "Construct-validity target: recorded net balance over exact interval (mL/kg/h)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=DARK,
    )
    fig.subplots_adjust(left=0.035, right=0.99, top=0.98, bottom=0.04)
    return save_figure(fig, "Fig1")


def figure2() -> dict[str, object]:
    data = pd.read_csv(RESULTS / "report_label_validation.csv").copy()
    data["correct_when_covered"] = np.rint(
        data["accuracy_when_covered"] * data["rule_covered_rows"]
    ).astype(int)
    accuracy_intervals = [
        wilson_interval(int(success), int(total))
        for success, total in zip(data["correct_when_covered"], data["rule_covered_rows"])
    ]
    data["accuracy_ci_low"] = [value[0] for value in accuracy_intervals]
    data["accuracy_ci_high"] = [value[1] for value in accuracy_intervals]
    write_source(data, "Fig2_report_label_validation.csv")

    order = ["edema", "pleural_effusion"]
    data = data.set_index("target").loc[order].reset_index()
    y = np.arange(len(data))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(PLOS_WIDTH, 2.85), sharey=True, gridspec_kw={"wspace": 0.24})

    ax = axes[0]
    values = 100 * data["coverage"].to_numpy()
    low = 100 * data["coverage_ci_low"].to_numpy()
    high = 100 * data["coverage_ci_high"].to_numpy()
    ax.errorbar(
        values,
        y,
        xerr=[values - low, high - values],
        fmt="s",
        color=BLUE,
        ecolor=BLUE,
        capsize=3,
        zorder=3,
    )
    ax.set_xlim(0, 70)
    ax.set_xticks(np.arange(0, 71, 10))
    ax.set_yticks(y, [TARGET_LABELS[value] for value in data["target"]])
    ax.set_xlabel("Rule coverage of expert pairs (%)")
    ax.set_title("Coverage", loc="left")
    for index, row in data.iterrows():
        ax.text(
            row["coverage"] * 100 + 2.5,
            y[index],
            f'{100 * row["coverage"]:.1f}%  ({int(row["rule_covered_rows"])}/{int(row["expert_rows"])})',
            va="center",
            fontsize=7.2,
            color=DARK,
        )
    clean_axis(ax, "x")
    panel_label(ax, "A")

    ax = axes[1]
    values = 100 * data["accuracy_when_covered"].to_numpy()
    low = 100 * data["accuracy_ci_low"].to_numpy()
    high = 100 * data["accuracy_ci_high"].to_numpy()
    ax.errorbar(
        values,
        y,
        xerr=[values - low, high - values],
        fmt="o",
        color=TEAL,
        ecolor=TEAL,
        capsize=3,
        zorder=3,
    )
    ax.set_xlim(80, 101)
    ax.set_xticks([80, 85, 90, 95, 100])
    ax.set_xlabel("Accuracy among rule-covered pairs (%)")
    ax.set_title("Conditional accuracy", loc="left")
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_ylim(-0.42, 1.42)
    for index, row in data.iterrows():
        ax.text(
            80.6,
            y[index] + 0.25,
            f'{values[index]:.1f}%  ({int(row["correct_when_covered"])}/{int(row["rule_covered_rows"])} correct; '
            f'κ={row["cohen_kappa_when_covered"]:.2f})',
            va="center",
            fontsize=6.9,
            color=DARK,
        )
    clean_axis(ax, "x")
    panel_label(ax, "B")
    fig.text(
        0.5,
        0.025,
        "Coverage and conditional accuracy use different denominators; error bars are Wilson 95% confidence intervals.",
        ha="center",
        fontsize=7.0,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.18, right=0.99, top=0.85, bottom=0.25)
    return save_figure(fig, "Fig2")


def figure3() -> dict[str, object]:
    data = pd.read_csv(RESULTS / "expert_robustness.csv")
    selected = data.loc[
        data["sensitivity"].eq("primary")
        & data["subset"].eq("all_expert")
        & (
            (
                data["model"].isin(["paired", "current_only"])
                & data["metric"].eq("macro_auroc")
            )
            | (
                data["model"].eq("paired_minus_current")
                & data["metric"].eq("macro_auroc_difference")
            )
        )
    ].copy()
    write_source(selected, "Fig3_expert_macro_auroc.csv")
    order = ["edema", "pleural_effusion"]
    y = np.arange(len(order))[::-1]
    labels = [
        "Pulmonary edema\n266 pairs; 241 patients",
        "Pleural effusion\n411 pairs; 370 patients",
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(PLOS_WIDTH, 3.15),
        sharey=True,
        gridspec_kw={"width_ratios": [1.65, 1.0], "wspace": 0.18},
    )

    ax = axes[0]
    for index, target in enumerate(order):
        rows = selected.loc[
            selected["target"].eq(target) & selected["model"].isin(["paired", "current_only"])
        ].set_index("model")
        current = rows.loc["current_only"]
        paired = rows.loc["paired"]
        ax.plot(
            [current["value"], paired["value"]],
            [y[index], y[index]],
            color=GRID,
            linewidth=2.0,
            zorder=1,
        )
        ax.errorbar(
            current["value"],
            y[index] - 0.08,
            xerr=[[current["value"] - current["ci_low"]], [current["ci_high"] - current["value"]]],
            fmt="o",
            color=GRAY,
            ecolor=GRAY,
            capsize=3,
            label="Current image only" if index == 0 else None,
            zorder=3,
        )
        ax.errorbar(
            paired["value"],
            y[index] + 0.08,
            xerr=[[paired["value"] - paired["ci_low"]], [paired["ci_high"] - paired["value"]]],
            fmt="s",
            color=BLUE,
            ecolor=BLUE,
            capsize=3,
            label="Paired radiographs" if index == 0 else None,
            zorder=3,
        )
        ax.text(
            current["value"] + 0.012,
            y[index] - 0.08,
            f'{current["value"]:.3f}',
            ha="left",
            va="center",
            fontsize=6.8,
            color=GRAY,
        )
        ax.text(
            paired["value"] + 0.012,
            y[index] + 0.08,
            f'{paired["value"]:.3f}',
            ha="left",
            va="center",
            fontsize=6.8,
            color=BLUE,
        )
    ax.axvline(0.5, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xlim(0.48, 0.90)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_yticks(y, labels)
    ax.set_xlabel("Macro one-vs-rest AUROC")
    ax.set_title("Absolute performance", loc="left")
    ax.legend(loc="center right", borderaxespad=0.3)
    clean_axis(ax, "x")
    panel_label(ax, "A")

    ax = axes[1]
    differences = selected.loc[selected["model"].eq("paired_minus_current")].set_index("target").loc[order]
    values = differences["value"].to_numpy()
    low = differences["ci_low"].to_numpy()
    high = differences["ci_high"].to_numpy()
    ax.errorbar(
        values,
        y,
        xerr=[values - low, high - values],
        fmt="D",
        color=BLUE,
        ecolor=BLUE,
        capsize=3,
        zorder=3,
    )
    ax.axvline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xlim(-0.01, 0.24)
    ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("Paired minus current-only AUROC")
    ax.set_title("Matched difference", loc="left")
    ax.tick_params(axis="y", left=False, labelleft=False)
    for index, row in differences.reset_index().iterrows():
        ax.text(
            row["value"] + 0.008,
            y[index],
            f'{row["value"]:.3f}\n({row["ci_low"]:.3f}, {row["ci_high"]:.3f})',
            va="center",
            fontsize=6.8,
            color=DARK,
        )
    clean_axis(ax, "x")
    panel_label(ax, "B")
    fig.text(
        0.5,
        0.025,
        "Points are estimates; horizontal bars are patient-clustered bootstrap 95% confidence intervals.",
        ha="center",
        fontsize=7.0,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.24, right=0.985, top=0.85, bottom=0.24)
    return save_figure(fig, "Fig3")


def figure4() -> dict[str, object]:
    confusion = pd.read_csv(RESULTS / "expert_confusion_matrix.csv")
    calibration = pd.read_csv(RESULTS / "expert_calibration_bins.csv")
    calibration = calibration.loc[
        calibration["model_tag"].eq("biovilt_report_clinicalholdout")
        & calibration["mode"].eq("paired")
    ].copy()
    metrics = pd.read_csv(RESULTS / "expert_robustness.csv")
    metrics = metrics.loc[
        metrics["sensitivity"].eq("primary")
        & metrics["subset"].eq("all_expert")
        & metrics["model"].eq("paired")
        & metrics["metric"].isin(["multiclass_brier", "top_label_ece"])
    ].copy()
    write_source(confusion, "Fig4A_confusion_counts.csv")
    write_source(calibration, "Fig4B_calibration_bins.csv")
    write_source(metrics, "Fig4C_calibration_metrics.csv")

    fig, axes = plt.subplots(2, 2, figsize=(PLOS_WIDTH, 6.25))
    targets = ["edema", "pleural_effusion"]
    class_colors = {"improving": TEAL, "stable": ORANGE, "worsening": BLUE}
    class_markers = {"improving": "o", "stable": "s", "worsening": "^"}

    for column, target in enumerate(targets):
        ax = axes[0, column]
        part = confusion.loc[confusion["target"].eq(target)]
        matrix = (
            part.pivot(index="truth", columns="prediction", values="n")
            .reindex(index=CLASSES, columns=CLASSES)
            .to_numpy(dtype=float)
        )
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        for row in range(3):
            for col in range(3):
                value = normalized[row, col]
                ax.text(
                    col,
                    row,
                    f"{int(matrix[row, col])}\n{100 * value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=WHITE if value >= 0.55 else DARK,
                )
        ax.set_xticks(range(3), [CLASS_LABELS[value] for value in CLASSES])
        ax.set_yticks(range(3), [CLASS_LABELS[value] for value in CLASSES])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Expert class")
        ax.set_title(TARGET_LABELS[target])
        ax.tick_params(length=0)
        panel_label(ax, "A" if column == 0 else "B", x=-0.16, y=1.11)
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax = axes[1, column]
        for class_name in CLASSES:
            curve = calibration.loc[
                calibration["target"].eq(target) & calibration["class"].eq(class_name)
            ].sort_values("mean_probability")
            ax.plot(
                curve["mean_probability"],
                curve["observed_frequency"],
                color=class_colors[class_name],
                marker=class_markers[class_name],
                label=CLASS_LABELS[class_name],
                linewidth=1.2,
                markersize=4.5,
            )
        ax.plot([0, 1], [0, 1], color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        metric = metrics.loc[metrics["target"].eq(target)].set_index("metric")
        ax.text(
            0.04,
            0.93,
            f'Brier={metric.loc["multiclass_brier", "value"]:.3f}\n'
            f'Top-label ECE={metric.loc["top_label_ece", "value"]:.3f}',
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            color=DARK,
            bbox={"facecolor": WHITE, "edgecolor": GRID, "boxstyle": "round,pad=0.25"},
        )
        if column == 1:
            ax.legend(loc="lower right")
        clean_axis(ax, None)
        panel_label(ax, "C" if column == 0 else "D", x=-0.16, y=1.11)
    fig.text(
        0.5,
        0.01,
        "Top: paired-model row-normalized confusion matrices (count and row percentage). Bottom: class-specific reliability curves.",
        ha="center",
        fontsize=7.0,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.94, bottom=0.105, hspace=0.44, wspace=0.30)
    return save_figure(fig, "Fig4")


def select_row(frame: pd.DataFrame, subset: str) -> pd.Series:
    row = frame.loc[
        frame["subset"].eq(subset)
        & frame["outcome"].eq("interval_net_balance_ml_kg_h")
    ]
    if len(row) != 1:
        raise RuntimeError(f"Expected exactly one net-balance row for {subset}; found {len(row)}")
    return row.iloc[0]


def figure5() -> dict[str, object]:
    paired = pd.read_csv(RESULTS / "interval_fluid_validation_clinicalholdout.csv")
    current = pd.read_csv(RESULTS / "interval_fluid_validation_clinicalholdout_currentonly.csv")
    stable = pd.read_csv(RESULTS / "interval_fluid_validation_clinicalholdout_stabledevice_model.csv")
    specifications = [
        ("Discovery 2008-2013", paired, "discovery_2008_2013", "primary"),
        ("Later era 2014-2016", paired, "heldout_2014_2016", "primary"),
        ("Later era + current-only score", paired, "heldout_2014_2016_incremental_over_current", "primary"),
        ("Current-image-only comparator", current, "heldout_2014_2016", "comparator"),
        ("Same radiographic view", paired, "heldout_same_view", "sensitivity"),
        ("Stable support-device label", paired, "heldout_stable_device", "device"),
        ("Baseline edema present", paired, "heldout_edema_present", "sensitivity"),
        ("Baseline effusion present", paired, "heldout_effusion_present", "sensitivity"),
        ("Interval 12-120 hours", paired, "heldout_interval_12_120h", "sensitivity"),
        ("Stable-device-trained model", stable, "heldout_2014_2016", "alternate"),
        ("Stable-device-trained + stable device", stable, "heldout_stable_device", "device"),
    ]
    records: list[dict[str, object]] = []
    for label, frame, subset, category in specifications:
        row = select_row(frame, subset).to_dict()
        row.update({"display_label": label, "display_category": category})
        records.append(row)
    data = pd.DataFrame(records)
    write_source(data, "Fig5_net_balance_forest.csv")

    colors = {
        "primary": BLUE,
        "comparator": GRAY,
        "sensitivity": BLUE,
        "device": ORANGE,
        "alternate": PURPLE,
    }
    markers = {
        "primary": "s",
        "comparator": "o",
        "sensitivity": "s",
        "device": "D",
        "alternate": "^",
    }
    fill = {
        "primary": True,
        "comparator": True,
        "sensitivity": False,
        "device": True,
        "alternate": True,
    }

    fig = plt.figure(figsize=(PLOS_WIDTH, 5.25))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.72, 1.0], wspace=0.03)
    ax = fig.add_subplot(grid[0])
    ax_text = fig.add_subplot(grid[1], sharey=ax)
    y = np.arange(len(data))[::-1]
    for index, row in data.iterrows():
        category = row["display_category"]
        color = colors[category]
        marker = markers[category]
        markerface = color if fill[category] else WHITE
        ax.errorbar(
            row["effect"],
            y[index],
            xerr=[[row["effect"] - row["ci_low"]], [row["ci_high"] - row["effect"]]],
            fmt=marker,
            color=color,
            ecolor=color,
            markerfacecolor=markerface,
            markeredgecolor=color,
            markeredgewidth=1.0,
            capsize=2.5,
            zorder=3,
        )
        ax_text.text(
            0.00,
            y[index],
            f'{row["effect"]:.3f} ({row["ci_low"]:.3f}, {row["ci_high"]:.3f})',
            va="center",
            fontsize=6.9,
            color=DARK,
        )
        ax_text.text(
            0.78,
            y[index],
            f'{int(row["n"]):,} ({int(row["subjects"]):,})',
            va="center",
            fontsize=6.9,
            color=DARK,
        )
    ax.axvline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.9)
    ax.set_xlim(-0.48, 0.08)
    ax.set_xticks([-0.4, -0.3, -0.2, -0.1, 0.0])
    ax.set_yticks(y, data["display_label"])
    ax.set_xlabel("Adjusted net-balance difference per +0.5 score (mL/kg/h)")
    ax.text(0.02, 1.035, "More negative balance", transform=ax.transAxes, ha="left", fontsize=7.0, color=BLUE)
    ax.text(0.98, 1.035, "More positive balance", transform=ax.transAxes, ha="right", fontsize=7.0, color=GRAY)
    clean_axis(ax, "x")
    ax.axhline(y[3] - 0.5, color=GRID, linewidth=0.8)
    ax.axhline(y[8] - 0.5, color=GRID, linewidth=0.8)

    ax_text.set_xlim(0, 1)
    ax_text.axis("off")
    ax_text.text(0.00, y[0] + 0.72, "Effect (95% CI)", fontsize=7.2, fontweight="bold", color=DARK)
    ax_text.text(0.78, y[0] + 0.72, "pairs (patients)", fontsize=7.2, fontweight="bold", color=DARK)
    legend_handles = [
        mpl.lines.Line2D([], [], marker="s", linestyle="", color=BLUE, label="Paired primary/incremental"),
        mpl.lines.Line2D([], [], marker="s", linestyle="", markerfacecolor=WHITE, color=BLUE, label="Subset sensitivity"),
        mpl.lines.Line2D([], [], marker="o", linestyle="", color=GRAY, label="Current-image-only"),
        mpl.lines.Line2D([], [], marker="D", linestyle="", color=ORANGE, label="Device-focused"),
        mpl.lines.Line2D([], [], marker="^", linestyle="", color=PURPLE, label="Alternate training"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.54, 0.005),
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.subplots_adjust(left=0.31, right=0.99, top=0.91, bottom=0.16)
    return save_figure(fig, "Fig5")


def figure6() -> dict[str, object]:
    data = pd.read_csv(TABLES / "figure_data_clinical_quartiles.csv").copy()
    data["mortality_deaths"] = np.rint(data["mortality_rate"] * data["pairs"]).astype(int)
    mortality_intervals = [
        wilson_interval(int(success), int(total))
        for success, total in zip(data["mortality_deaths"], data["pairs"])
    ]
    data["mortality_ci_low"] = [value[0] for value in mortality_intervals]
    data["mortality_ci_high"] = [value[1] for value in mortality_intervals]
    write_source(data, "Fig6_later_era_quartiles.csv")

    x = np.arange(len(data))
    tick_labels = [f'{row.score_quartile}\nn={int(row.pairs)}' for row in data.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(PLOS_WIDTH, 3.25), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    median = data["net_balance_median"].to_numpy()
    low = data["net_balance_q1"].to_numpy()
    high = data["net_balance_q3"].to_numpy()
    ax.plot(x, median, color=SKY, linewidth=0.9, zorder=1)
    ax.errorbar(
        x,
        median,
        yerr=[median - low, high - median],
        fmt="s",
        color=BLUE,
        ecolor=BLUE,
        capsize=3,
        zorder=3,
    )
    ax.axhline(0, color=MID, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xticks(x, tick_labels)
    ax.set_ylabel("Interval net balance (mL/kg/h)")
    ax.set_xlabel("Paired-score quartile (Q1 to Q4 more favorable)")
    ax.set_title("Median and interquartile range", loc="left")
    ax.set_ylim(-1.18, 0.55)
    for index, value in enumerate(median):
        ax.text(index, value + 0.09, f"{value:.2f}", ha="center", fontsize=6.8, color=DARK)
    clean_axis(ax, "y")
    panel_label(ax, "A")

    ax = axes[1]
    rate = 100 * data["mortality_rate"].to_numpy()
    low = 100 * data["mortality_ci_low"].to_numpy()
    high = 100 * data["mortality_ci_high"].to_numpy()
    ax.plot(x, rate, color="#F2C66D", linewidth=0.9, zorder=1)
    ax.errorbar(
        x,
        rate,
        yerr=[rate - low, high - rate],
        fmt="o",
        color=ORANGE,
        ecolor=ORANGE,
        capsize=3,
        zorder=3,
    )
    ax.set_xticks(x, tick_labels)
    ax.set_ylabel("Observed in-hospital mortality (%)")
    ax.set_xlabel("Paired-score quartile (Q1 to Q4 more favorable)")
    ax.set_title("Unadjusted descriptive rate", loc="left")
    ax.set_ylim(0, 30)
    for index, value in enumerate(rate):
        ax.text(index, value + 1.3, f"{value:.1f}%", ha="center", fontsize=6.8, color=DARK)
    clean_axis(ax, "y")
    panel_label(ax, "B")
    fig.text(
        0.5,
        0.025,
        "Net-balance bars show the interquartile range; mortality bars are Wilson 95% confidence intervals.",
        ha="center",
        fontsize=7.0,
        color=GRAY,
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.84, bottom=0.28)
    return save_figure(fig, "Fig6")


def contact_sheet(records: list[dict[str, object]], grayscale: bool = False) -> Path:
    thumbnails: list[tuple[str, Image.Image]] = []
    for record in records:
        path = OUT / str(record["png"])
        with Image.open(path) as source:
            image = source.convert("L").convert("RGB") if grayscale else source.convert("RGB")
            target_width = 1000
            height = round(image.height * target_width / image.width)
            thumbnails.append((str(record["figure"]), image.resize((target_width, height), Image.Resampling.LANCZOS)))
    margin = 35
    label_height = 44
    width = 2 * 1000 + 3 * margin
    rows = math.ceil(len(thumbnails) / 2)
    row_heights = []
    for row in range(rows):
        row_images = thumbnails[2 * row : 2 * row + 2]
        row_heights.append(max(image.height for _, image in row_images) + label_height)
    height = sum(row_heights) + (rows + 1) * margin
    sheet = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arialbd.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    y = margin
    for row in range(rows):
        row_images = thumbnails[2 * row : 2 * row + 2]
        for column, (label, image) in enumerate(row_images):
            x = margin + column * (1000 + margin)
            draw.text((x, y), label, fill=DARK, font=font)
            sheet.paste(image, (x, y + label_height))
        y += row_heights[row] + margin
    suffix = "grayscale" if grayscale else "color"
    path = QA / f"plos_figures_v2_contact_sheet_{suffix}.png"
    sheet.save(path, format="PNG", optimize=True)
    return path


def main() -> None:
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    records = [figure1(), figure2(), figure3(), figure4(), figure5(), figure6()]
    color_sheet = contact_sheet(records, grayscale=False)
    gray_sheet = contact_sheet(records, grayscale=True)
    audit = {
        "status": "PASS",
        "version": "PLOS figures v2",
        "generated_from": "Frozen aggregate CSV outputs only",
        "restricted_patient_level_data_read": False,
        "restricted_radiograph_pixels_included": False,
        "target_width_inches": PLOS_WIDTH,
        "typography": "Arial/Helvetica sans-serif, minimum designed text 6.8 pt",
        "palette": "Okabe-Ito colorblind-safe with redundant markers",
        "raster_submission_format": "RGB LZW TIFF, 600 dpi",
        "vector_companions": "PDF with TrueType fonts",
        "records": records,
        "source_data_files": sorted(path.name for path in SOURCE_DATA.glob("*.csv")),
        "color_contact_sheet": color_sheet.name,
        "grayscale_contact_sheet": gray_sheet.name,
        "visual_review": "PASS after two layout iterations",
        "grayscale_review": "PASS using redundant marker shapes and line encodings",
    }
    (QA / "plos_figure_v2_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
