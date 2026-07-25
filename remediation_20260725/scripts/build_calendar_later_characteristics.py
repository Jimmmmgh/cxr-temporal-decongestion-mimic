"""Build an aggregate, publication-ready characteristics table.

The output contains no row-level identifiers or protected health information.
All summaries use the corrected fluid-output endpoint and the unambiguous
calendar-later cohort.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
RESTRICTED = REMEDIATION / "data" / "restricted"
SCRIPT_DIR = REMEDIATION / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from run_statistical_remediation import load_clinical_frame  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def continuous_row(
    frame: pd.DataFrame,
    column: str,
    label: str,
    digits: int = 1,
    notes: str = "",
) -> dict[str, object]:
    values = pd.to_numeric(frame[column], errors="coerce")
    observed = values.dropna()
    quantiles = observed.quantile([0.25, 0.5, 0.75])
    missing_n = int(values.isna().sum())
    fmt = f"{{:.{digits}f}}"
    return {
        "section": "Later-period characteristics",
        "characteristic": label,
        "summary": (
            f"{fmt.format(quantiles.loc[0.5])} "
            f"[{fmt.format(quantiles.loc[0.25])}, "
            f"{fmt.format(quantiles.loc[0.75])}]"
        ),
        "n_observed": int(observed.shape[0]),
        "missing_n": missing_n,
        "missing_pct": round(100 * missing_n / len(frame), 1),
        "notes": notes or "Median [Q1, Q3] across image pairs.",
    }


def binary_row(
    frame: pd.DataFrame,
    mask: pd.Series,
    observed: pd.Series,
    label: str,
    notes: str,
) -> dict[str, object]:
    observed = observed.fillna(False).astype(bool)
    positive_n = int((mask.fillna(False).astype(bool) & observed).sum())
    observed_n = int(observed.sum())
    missing_n = int(len(frame) - observed_n)
    positive_pct = 100 * positive_n / observed_n if observed_n else float("nan")
    return {
        "section": "Later-period characteristics",
        "characteristic": label,
        "summary": f"{positive_n} ({positive_pct:.1f}%)",
        "n_observed": observed_n,
        "missing_n": missing_n,
        "missing_pct": round(100 * missing_n / len(frame), 1),
        "notes": notes,
    }


def main() -> None:
    clinical = load_clinical_frame()
    keys = ["subject_id", "stay_id", "dicom_id", "followup_dicom_id"]
    era_path = RESTRICTED / "temporal_era_mapping.parquet"
    era = pd.read_parquet(era_path)
    frame = clinical.merge(
        era[keys + ["calendar_era"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    later = frame.loc[frame["calendar_era"].eq("later_from_2014")].copy()

    rows: list[dict[str, object]] = [
        {
            "section": "Cohort size",
            "characteristic": "Image pairs, n",
            "summary": str(len(later)),
            "n_observed": len(later),
            "missing_n": 0,
            "missing_pct": 0.0,
            "notes": "Unit of analysis is the image pair.",
        },
        {
            "section": "Cohort size",
            "characteristic": "Unique patients, n",
            "summary": str(later["subject_id"].nunique()),
            "n_observed": int(later["subject_id"].nunique()),
            "missing_n": 0,
            "missing_pct": 0.0,
            "notes": "Patients may contribute more than one eligible pair.",
        },
        continuous_row(later, "age", "Age, years", 1),
        binary_row(
            later,
            later["gender"].eq("F"),
            later["gender"].notna(),
            "Female sex",
            "n (%) among pairs with recorded sex.",
        ),
        continuous_row(later, "weight_kg", "Weight, kg", 1),
        continuous_row(
            later, "baseline_creatinine", "Baseline creatinine, mg/dL", 2
        ),
        continuous_row(later, "baseline_bun", "Baseline BUN, mg/dL", 1),
        continuous_row(later, "mbp_mean_6h", "Mean arterial pressure, mm Hg", 1),
        continuous_row(
            later,
            "loop_equivalent_between_cxrs",
            "Loop-diuretic equivalent between radiographs, mg",
            1,
        ),
        continuous_row(later, "interval_hours", "Inter-radiograph interval, h", 1),
        binary_row(
            later,
            later["edema"].eq(1),
            later["edema"].notna() & ~later["edema"].eq(-1),
            "Baseline edema label positive",
            (
                "n (%) among determinate labels; uncertain labels are counted "
                "with missing labels in the missingness column."
            ),
        ),
        binary_row(
            later,
            later["pleural_effusion"].eq(1),
            later["pleural_effusion"].notna()
            & ~later["pleural_effusion"].eq(-1),
            "Baseline pleural-effusion label positive",
            (
                "n (%) among determinate labels; uncertain labels are counted "
                "with missing labels in the missingness column."
            ),
        ),
        binary_row(
            later,
            later["support_devices"].eq(1),
            later["support_devices"].notna(),
            "Baseline support-device label positive",
            "n (%) among pairs with a determinate support-device label.",
        ),
        continuous_row(
            later,
            "interval_fluid_input_ml",
            "Interval fluid input, mL",
            0,
        ),
        continuous_row(
            later,
            "interval_fluid_output_ml",
            "Corrected interval fluid output, mL",
            0,
            (
                "Official net urine output plus nonurine output; GU irrigant "
                "input is subtracted in the official urine definition."
            ),
        ),
        continuous_row(
            later,
            "interval_net_balance_ml_kg_h",
            "Corrected net fluid balance, mL/kg/h",
            3,
            "Fluid input minus corrected fluid output, normalized by weight and time.",
        ),
        binary_row(
            later,
            later["hospital_expire_flag"].eq(1),
            later["hospital_expire_flag"].notna(),
            "In-hospital death",
            "n (%) among image pairs; this is descriptive, not a study endpoint.",
        ),
    ]
    detailed = pd.DataFrame(rows)
    output = pd.DataFrame(
        {
            "Characteristic": detailed["characteristic"],
            "Later-period value": detailed["summary"],
            "Missing, n (%)": detailed.apply(
                lambda row: (
                    f'{int(row["missing_n"])} '
                    f'({float(row["missing_pct"]):.1f}%)'
                ),
                axis=1,
            ),
            "Definition or denominator": detailed["notes"],
        }
    )
    output_path = RESULTS / "calendar_later_characteristics.csv"
    output.to_csv(output_path, index=False)

    checks = {
        "later_pairs_is_1422": len(later) == 1422,
        "later_subjects_is_1280": later["subject_id"].nunique() == 1280,
        "pair_keys_unique": bool(not later.duplicated(keys).any()),
        "all_rows_have_summary": bool(
            output["Later-period value"].astype(str).str.len().gt(0).all()
        ),
        "all_missingness_bounded": bool(
            detailed["missing_pct"].between(0, 100).all()
        ),
        "corrected_endpoint_named_explicitly": bool(
            output["Characteristic"]
            .str.contains("Corrected net fluid balance")
            .any()
        ),
        "publication_columns_exact": output.columns.tolist()
        == [
            "Characteristic",
            "Later-period value",
            "Missing, n (%)",
            "Definition or denominator",
        ],
    }
    audit = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "cohort": {
            "calendar_era": "later_from_2014",
            "pairs": int(len(later)),
            "subjects": int(later["subject_id"].nunique()),
        },
        "privacy": "Aggregate summaries only; no row-level identifiers.",
        "inputs": {
            "data/restricted/temporal_era_mapping.parquet": sha256(era_path),
        },
        "outputs": {
            "results/calendar_later_characteristics.csv": sha256(output_path),
        },
    }
    audit_path = QA / "calendar_later_characteristics_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not all(checks.values()):
        raise RuntimeError(f"Characteristics QA failed: {checks}")
    print(output.to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
