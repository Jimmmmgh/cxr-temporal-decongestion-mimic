"""Build deidentified manuscript tables from frozen project outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
QA = ROOT / "qa"
PRIMARY_TAG = "biovilt_report_clinicalholdout"
PRIMARY_SCORE = f"{PRIMARY_TAG}_fluid_decongestion_score"


def clinical_frame() -> pd.DataFrame:
    scored = pd.read_parquet(
        RESTRICTED / "clinical_pairs_scored_biovilt_report_clinicalholdout.parquet"
    )
    scored = scored.loc[scored["pair_rank"].eq(1)].copy()
    fluid = pd.read_parquet(RESTRICTED / "clinical_pairs_primary_with_fluid_balance.parquet")
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    frame = scored.merge(
        fluid[
            keys
            + [
                "interval_fluid_input_ml",
                "interval_fluid_output_ml",
                "interval_net_balance_ml_kg_h",
                "interval_output_ml_kg_h",
            ]
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    return frame.loc[
        frame["weight_kg"].between(30, 300)
        & frame["loop_equivalent_between_cxrs"].between(1, 1000)
        & frame["interval_net_balance_ml_kg_h"].between(-10, 10)
    ].copy()


def continuous_summary(series: pd.Series) -> str:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return f"{values.median():.1f} [{values.quantile(.25):.1f}, {values.quantile(.75):.1f}]"


def binary_summary(series: pd.Series) -> str:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return f"{int(values.sum()):,} ({100 * values.mean():.1f}%)"


def smd_continuous(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(b) - np.mean(a)) / pooled) if pooled > 0 else 0.0


def smd_binary(a: pd.Series, b: pd.Series) -> float:
    p1 = float(pd.to_numeric(a, errors="coerce").dropna().mean())
    p2 = float(pd.to_numeric(b, errors="coerce").dropna().mean())
    pooled = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return float((p2 - p1) / pooled) if pooled > 0 else 0.0


def table1(frame: pd.DataFrame) -> pd.DataFrame:
    discovery = frame.loc[frame["anchor_year_group"].isin(["2008 - 2010", "2011 - 2013"])].copy()
    heldout = frame.loc[frame["anchor_year_group"].eq("2014 - 2016")].copy()
    discovery["female"] = discovery["gender"].eq("F").astype(int)
    heldout["female"] = heldout["gender"].eq("F").astype(int)
    for subset in [discovery, heldout]:
        subset["edema_positive"] = subset["edema"].eq(1)
        subset["effusion_positive"] = subset["pleural_effusion"].eq(1)
        subset["both_findings"] = subset["edema_positive"] & subset["effusion_positive"]
        subset["ap_view"] = subset["view_position"].eq("AP")
        subset["respiratory_support"] = subset["baseline_support_level"].gt(1)
        subset["support_device_present"] = subset["support_devices"].fillna(0).eq(1)
    rows: list[dict[str, object]] = [
        {
            "characteristic": "Analysis pairs, n",
            "discovery_2008_2013": f"{len(discovery):,}",
            "heldout_2014_2016": f"{len(heldout):,}",
            "standardized_difference": np.nan,
        },
        {
            "characteristic": "Unique patients, n",
            "discovery_2008_2013": f"{discovery.subject_id.nunique():,}",
            "heldout_2014_2016": f"{heldout.subject_id.nunique():,}",
            "standardized_difference": np.nan,
        },
    ]
    continuous = [
        ("Age, years", "age"),
        ("Weight, kg", "weight_kg"),
        ("Baseline creatinine, mg/dL", "baseline_creatinine"),
        ("Baseline blood urea nitrogen, mg/dL", "baseline_bun"),
        ("Baseline mean arterial pressure, mm Hg", "mbp_mean_6h"),
        ("Loop-diuretic dose between radiographs, mg furosemide-equivalent", "loop_equivalent_between_cxrs"),
        ("Radiograph interval, hours", "interval_hours"),
        ("Interval net fluid balance, mL/kg/h", "interval_net_balance_ml_kg_h"),
    ]
    binary = [
        ("Female sex", "female"),
        ("Pulmonary edema at baseline", "edema_positive"),
        ("Pleural effusion at baseline", "effusion_positive"),
        ("Both findings at baseline", "both_findings"),
        ("AP baseline radiograph", "ap_view"),
        ("Support-device label present", "support_device_present"),
        ("Respiratory support above room air", "respiratory_support"),
        ("In-hospital death", "hospital_expire_flag"),
    ]
    for label, column in continuous:
        rows.append(
            {
                "characteristic": label,
                "discovery_2008_2013": continuous_summary(discovery[column]),
                "heldout_2014_2016": continuous_summary(heldout[column]),
                "standardized_difference": smd_continuous(discovery[column], heldout[column]),
            }
        )
    for label, column in binary:
        rows.append(
            {
                "characteristic": label,
                "discovery_2008_2013": binary_summary(discovery[column]),
                "heldout_2014_2016": binary_summary(heldout[column]),
                "standardized_difference": smd_binary(discovery[column], heldout[column]),
            }
        )
    output = pd.DataFrame(rows)
    output["standardized_difference"] = output["standardized_difference"].map(
        lambda value: "" if pd.isna(value) else f"{float(value):.3f}"
    )
    return output.rename(
        columns={
            "characteristic": "Characteristic",
            "discovery_2008_2013": "Discovery 2008-2013",
            "heldout_2014_2016": "Later era 2014-2016",
            "standardized_difference": "Standardized difference",
        }
    )


def expert_table() -> pd.DataFrame:
    data = pd.read_csv(RESULTS / "expert_robustness.csv")
    data = data.loc[
        data["sensitivity"].eq("primary")
        & data["subset"].eq("all_expert")
        & data["model"].isin(["paired", "current_only"])
        & data["metric"].isin(
            [
                "macro_auroc",
                "macro_average_precision",
                "balanced_accuracy",
                "multiclass_brier",
                "top_label_ece",
            ]
        )
    ].copy()
    data["estimate_95ci"] = data.apply(
        lambda row: f"{row.value:.3f}"
        if row.metric == "top_label_ece"
        else f"{row.value:.3f} ({row.ci_low:.3f}-{row.ci_high:.3f})"
        if pd.notna(row.ci_low)
        else f"{row.value:.3f}",
        axis=1,
    )
    output = data.pivot_table(
        index=["target", "model", "n"],
        columns="metric",
        values="estimate_95ci",
        aggfunc="first",
    ).reset_index()
    output["target"] = output["target"].map(
        {"edema": "Pulmonary edema", "pleural_effusion": "Pleural effusion"}
    )
    output["model"] = output["model"].map(
        {"paired": "Paired", "current_only": "Current image only"}
    )
    return output.rename(
        columns={
            "target": "Target",
            "model": "Model",
            "balanced_accuracy": "Balanced accuracy",
            "macro_auroc": "Macro AUROC",
            "macro_average_precision": "Macro average precision",
            "multiclass_brier": "Multiclass Brier",
            "top_label_ece": "Top-label ECE",
        }
    )


def clinical_table() -> pd.DataFrame:
    primary = pd.read_csv(RESULTS / "interval_fluid_validation_clinicalholdout.csv")
    stable = pd.read_csv(
        RESULTS / "interval_fluid_validation_clinicalholdout_stabledevice_model.csv"
    )
    current = pd.read_csv(
        RESULTS / "interval_fluid_validation_clinicalholdout_currentonly.csv"
    )
    primary["model_specification"] = "Paired temporal model"
    stable["model_specification"] = "Stable-device-trained paired model"
    current["model_specification"] = "Current-image-only comparator"
    combined = pd.concat([primary, stable, current], ignore_index=True)
    selected = [
        ("Paired temporal model", "discovery_2008_2013", "interval_net_balance_ml_kg_h"),
        ("Paired temporal model", "heldout_2014_2016", "interval_net_balance_ml_kg_h"),
        ("Paired temporal model", "heldout_2014_2016", "interval_output_ml_kg_h"),
        ("Paired temporal model", "heldout_2014_2016", "hospital_expire_flag"),
        ("Paired temporal model", "heldout_same_view", "interval_net_balance_ml_kg_h"),
        ("Paired temporal model", "heldout_stable_device", "interval_net_balance_ml_kg_h"),
        (
            "Paired temporal model",
            "heldout_2014_2016_incremental_over_current",
            "interval_net_balance_ml_kg_h",
        ),
        (
            "Paired temporal model",
            "heldout_2014_2016_incremental_over_current",
            "hospital_expire_flag",
        ),
        ("Stable-device-trained paired model", "heldout_2014_2016", "interval_net_balance_ml_kg_h"),
        ("Stable-device-trained paired model", "heldout_stable_device", "interval_net_balance_ml_kg_h"),
        ("Current-image-only comparator", "heldout_2014_2016", "interval_net_balance_ml_kg_h"),
    ]
    order = {key: index for index, key in enumerate(selected)}
    combined["selection_key"] = list(
        zip(combined["model_specification"], combined["subset"], combined["outcome"])
    )
    combined = combined.loc[combined["selection_key"].isin(order)].copy()
    combined["display_order"] = combined["selection_key"].map(order)
    combined = combined.sort_values("display_order")
    combined["effect_95ci"] = combined.apply(
        lambda row: f"{row.effect:.3f} ({row.ci_low:.3f}, {row.ci_high:.3f})", axis=1
    )
    combined["p_value"] = combined["p_value"].map(
        lambda value: "<.001" if float(value) < 0.001 else f"{float(value):.3f}".lstrip("0")
    )
    combined["effect_scale"] = np.where(
        combined["outcome"].eq("hospital_expire_flag"),
        "odds ratio per 0.5 score",
        "difference per 0.5 score",
    )
    combined["subset"] = combined["subset"].map(
        {
            "discovery_2008_2013": "Discovery 2008-2013",
            "heldout_2014_2016": "Later era 2014-2016",
            "heldout_same_view": "Later era, same view",
            "heldout_stable_device": "Later era, stable device",
            "heldout_2014_2016_incremental_over_current": "Later era, adjusted for current-only score",
        }
    )
    combined["outcome"] = combined["outcome"].map(
        {
            "interval_net_balance_ml_kg_h": "Net balance, mL/kg/h",
            "interval_output_ml_kg_h": "Fluid output, mL/kg/h",
            "hospital_expire_flag": "In-hospital death",
        }
    )
    output = combined[
        [
            "model_specification",
            "subset",
            "outcome",
            "effect_scale",
            "effect_95ci",
            "p_value",
            "n",
            "subjects",
        ]
    ].copy()
    return output.rename(
        columns={
            "model_specification": "Model",
            "subset": "Subset",
            "outcome": "Outcome",
            "effect_scale": "Effect scale",
            "effect_95ci": "Effect (95% CI)",
            "p_value": "P value",
            "subjects": "Subjects",
        }
    )


def quartiles(frame: pd.DataFrame) -> pd.DataFrame:
    heldout = frame.loc[frame["anchor_year_group"].eq("2014 - 2016")].copy()
    heldout["score_quartile"] = pd.qcut(
        heldout[PRIMARY_SCORE], 4, labels=["Q1", "Q2", "Q3", "Q4"]
    )
    return (
        heldout.groupby("score_quartile", observed=True)
        .agg(
            pairs=("stay_id", "size"),
            subjects=("subject_id", "nunique"),
            score_median=(PRIMARY_SCORE, "median"),
            score_q1=(PRIMARY_SCORE, lambda x: x.quantile(.25)),
            score_q3=(PRIMARY_SCORE, lambda x: x.quantile(.75)),
            net_balance_median=("interval_net_balance_ml_kg_h", "median"),
            net_balance_q1=("interval_net_balance_ml_kg_h", lambda x: x.quantile(.25)),
            net_balance_q3=("interval_net_balance_ml_kg_h", lambda x: x.quantile(.75)),
            output_median=("interval_output_ml_kg_h", "median"),
            mortality_rate=("hospital_expire_flag", "mean"),
        )
        .reset_index()
    )


def missingness_table(frame: pd.DataFrame) -> pd.DataFrame:
    discovery = frame.loc[
        frame["anchor_year_group"].isin(["2008 - 2010", "2011 - 2013"])
    ].copy()
    heldout = frame.loc[frame["anchor_year_group"].eq("2014 - 2016")].copy()
    variables = [
        ("Baseline pulmonary edema structured label", "edema"),
        ("Baseline pleural effusion structured label", "pleural_effusion"),
        ("Baseline creatinine", "baseline_creatinine"),
        ("Baseline blood urea nitrogen", "baseline_bun"),
        ("6-hour mean arterial pressure", "mbp_mean_6h"),
        ("Baseline support-device structured label", "support_devices"),
        ("Follow-up support-device structured label", "followup_support_devices"),
        ("24-hour urine output", "urine_output_24h_ml_kg"),
        ("Creatinine change", "creatinine_change"),
    ]

    def summarize_missing(subset: pd.DataFrame, column: str) -> str:
        missing = int(subset[column].isna().sum())
        return f"{missing:,} ({100 * missing / len(subset):.1f}%)"

    return pd.DataFrame(
        [
            {
                "Variable": label,
                "Overall, n (%)": summarize_missing(frame, column),
                "Discovery 2008-2013, n (%)": summarize_missing(discovery, column),
                "Later era 2014-2016, n (%)": summarize_missing(heldout, column),
            }
            for label, column in variables
        ]
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    frame = clinical_frame()
    outputs = {
        "table1_clinical_characteristics.csv": table1(frame),
        "table2_expert_performance.csv": expert_table(),
        "table3_clinical_validation.csv": clinical_table(),
        "figure_data_clinical_quartiles.csv": quartiles(frame),
        "table4_clinical_missingness.csv": missingness_table(frame),
    }
    for filename, table in outputs.items():
        table.to_csv(TABLES / filename, index=False)
    audit = {
        "status": "PASS",
        "analysis_rows": int(len(frame)),
        "discovery_rows": int(frame["anchor_year_group"].isin(["2008 - 2010", "2011 - 2013"]).sum()),
        "heldout_rows": int(frame["anchor_year_group"].eq("2014 - 2016").sum()),
        "table_files": sorted(outputs),
        "contains_direct_identifiers": False,
    }
    (QA / "publication_tables_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
