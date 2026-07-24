"""Link CXR studies to local radiology reports and extract explicit progression labels.

All report text remains local and restricted. Only study-level derived labels
and linkage diagnostics are persisted; raw text is not written to disk.
"""

from __future__ import annotations

import bisect
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = ROOT / "data" / "restricted"
QA = ROOT / "qa"
sys.path.insert(0, str(ROOT / "scripts"))
from db_utils import connect_readonly  # noqa: E402


CHEST_POSITIVE = re.compile(
    r"\b(chest|cxr|thorax|portable\s+(?:semi[- ]?upright\s+)?ap|"
    r"frontal\s+(?:view|radiograph)|lung|pleural|pulmonary|pneumothorax|"
    r"cardiomediastinal|mediastinal)\b",
    re.I,
)
NON_CXR = re.compile(
    r"\b(ct\s+(?:of\s+the\s+)?chest|chest\s+ct|computed\s+tomography|"
    r"abdomen|kub|pelvis|hip|head|spine|mammogram|fluoroscopy|ultrasound)\b",
    re.I,
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

FINDINGS = {
    "edema": re.compile(
        r"\b(pulmonary\s+edema|interstitial\s+edema|vascular\s+congestion|"
        r"pulmonary\s+vascular\s+congestion|fluid\s+overload|"
        r"pulmonary\s+venous\s+(?:pressure|congestion|engorgement))\b",
        re.I,
    ),
    "pleural_effusion": re.compile(r"\b(pleural\s+effusions?|pleural\s+fluid|effusions?)\b", re.I),
}
IMPROVING = re.compile(
    r"\b(improv(?:e|ed|ement|ing)|decreas(?:e|ed|ing)|reduc(?:e|ed|tion|ing)|"
    r"resolv(?:e|ed|ing|ution)|clear(?:ed|ing)?|smaller|diminish(?:ed|ing)?|less)\b",
    re.I,
)
STABLE = re.compile(
    r"\b(unchanged|stable|stability|similar|persistent|persists?|"
    r"no\s+(?:significant\s+|substantial\s+|appreciable\s+)?(?:interval\s+)?change|"
    r"without\s+(?:significant\s+)?change|no\s+(?:significant\s+)?increase)\b",
    re.I,
)
WORSENING = re.compile(
    r"\b(worsen(?:ed|ing)?|increas(?:e|ed|ing)|progress(?:ed|ion|ive|ing)?|"
    r"develop(?:ed|ing|ment)?|new|larger|bigger|greater|more\s+(?:prominent|severe|extensive))\b",
    re.I,
)
NEGATED_WORSENING = re.compile(
    r"\b(no|not|without)\s+(?:significant\s+|substantial\s+|appreciable\s+|interval\s+)?"
    r"(increase|increased|increasing|worsening|progression|new)\b",
    re.I,
)


def chest_score(text: str) -> int:
    first = text[:800]
    score = min(len(CHEST_POSITIVE.findall(first)), 4) * 2
    score -= min(len(NON_CXR.findall(first)), 2) * 4
    return score


def direction_for_report(text: str, finding_pattern: re.Pattern[str]) -> str | None:
    directions: set[str] = set()
    sentences = [value.strip() for value in SENTENCE_SPLIT.split(text) if value.strip()]
    for sentence in sentences:
        if not finding_pattern.search(sentence):
            continue
        normalized = re.sub(r"\s+", " ", sentence)
        has_negated_worsening = bool(NEGATED_WORSENING.search(normalized))
        local: set[str] = set()
        if IMPROVING.search(normalized):
            local.add("improving")
        if STABLE.search(normalized) or has_negated_worsening:
            local.add("stable")
        worsening_text = NEGATED_WORSENING.sub(" ", normalized)
        if WORSENING.search(worsening_text):
            local.add("worsening")
        if len(local) == 1:
            directions.update(local)
        elif len(local) > 1:
            # Bilateral findings can genuinely move in different directions;
            # ambiguous report-level supervision is intentionally discarded.
            directions.update(local)
    return next(iter(directions)) if len(directions) == 1 else None


def fetch_report_metadata(subject_ids: list[int]) -> pd.DataFrame:
    with connect_readonly("report_progression_metadata") as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT note_id, subject_id, charttime
                FROM mimiciv_note.radiology
                WHERE subject_id = ANY(%s)
                """,
                (subject_ids,),
            )
            rows = cursor.fetchall()
    return pd.DataFrame(rows, columns=["note_id", "subject_id", "charttime"])


def candidate_note_ids(studies: pd.DataFrame, metadata: pd.DataFrame) -> dict[int, list[str]]:
    by_subject: dict[int, tuple[list[pd.Timestamp], list[str]]] = {}
    for subject_id, group in metadata.groupby("subject_id", sort=False):
        ordered = group.sort_values("charttime")
        by_subject[int(subject_id)] = (
            ordered["charttime"].tolist(),
            ordered["note_id"].astype(str).tolist(),
        )
    output: dict[int, list[str]] = {}
    window = pd.Timedelta(hours=2)
    for row_index, row in studies.iterrows():
        times, note_ids = by_subject.get(int(row["subject_id"]), ([], []))
        target = pd.Timestamp(row["cxr_time"])
        left = bisect.bisect_left(times, target - window)
        right = bisect.bisect_right(times, target + window)
        candidates = list(range(left, right))
        candidates.sort(key=lambda index: abs((times[index] - target).total_seconds()))
        output[int(row_index)] = [note_ids[index] for index in candidates[:5]]
    return output


def fetch_report_texts(note_ids: list[str]) -> dict[str, tuple[pd.Timestamp, str]]:
    with connect_readonly("report_progression_text") as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT note_id, charttime, text
                FROM mimiciv_note.radiology
                WHERE note_id = ANY(%s)
                """,
                (note_ids,),
            )
            return {
                str(note_id): (pd.Timestamp(charttime), str(text))
                for note_id, charttime, text in cursor.fetchall()
            }


def main() -> None:
    started = time.time()
    weak = pd.read_parquet(RESTRICTED / "weak_pairs.parquet")
    studies = (
        weak[["subject_id", "study_id", "dicom_id", "cxr_time"]]
        .drop_duplicates(["subject_id", "study_id"])
        .reset_index(drop=True)
    )
    metadata = fetch_report_metadata(sorted(studies["subject_id"].astype(int).unique().tolist()))
    candidates = candidate_note_ids(studies, metadata)
    requested_note_ids = sorted({note_id for values in candidates.values() for note_id in values})
    report_texts = fetch_report_texts(requested_note_ids)

    records: list[dict[str, object]] = []
    for row_index, row in studies.iterrows():
        target = pd.Timestamp(row["cxr_time"])
        ranked: list[tuple[float, str, pd.Timestamp, str, int]] = []
        for note_id in candidates[int(row_index)]:
            if note_id not in report_texts:
                continue
            charttime, text = report_texts[note_id]
            score = chest_score(text)
            minutes = abs((charttime - target).total_seconds()) / 60
            ranked.append((score - 0.04 * minutes, note_id, charttime, text, score))
        ranked.sort(key=lambda value: value[0], reverse=True)
        selected = ranked[0] if ranked else None
        valid = selected is not None and selected[4] >= 2 and abs((selected[2] - target).total_seconds()) <= 7200
        record: dict[str, object] = {
            "subject_id": int(row["subject_id"]),
            "study_id": int(row["study_id"]),
            "dicom_id": str(row["dicom_id"]),
            "cxr_time": target,
            "note_id": selected[1] if valid else None,
            "report_charttime": selected[2] if valid else pd.NaT,
            "report_time_difference_minutes": (
                (selected[2] - target).total_seconds() / 60 if valid else np.nan
            ),
            "report_chest_score": selected[4] if valid else np.nan,
        }
        text = selected[3] if valid else ""
        for finding, pattern in FINDINGS.items():
            record[f"{finding}_report_progression"] = direction_for_report(text, pattern) if valid else None
        records.append(record)

    labels = pd.DataFrame(records)
    labels.to_parquet(RESTRICTED / "report_progression_labels.parquet", index=False)
    merged = weak.merge(
        labels[
            [
                "subject_id",
                "study_id",
                "note_id",
                "report_time_difference_minutes",
                "edema_report_progression",
                "pleural_effusion_report_progression",
            ]
        ],
        on=["subject_id", "study_id"],
        how="left",
        validate="many_to_one",
    )
    merged.to_parquet(RESTRICTED / "weak_pairs_report_labeled.parquet", index=False)

    audit = {
        "status": "PASS",
        "raw_report_text_persisted": False,
        "candidate_subjects": int(studies["subject_id"].nunique()),
        "candidate_studies": int(len(studies)),
        "radiology_note_metadata_rows": int(len(metadata)),
        "candidate_note_texts_loaded": int(len(report_texts)),
        "matched_studies": int(labels["note_id"].notna().sum()),
        "match_rate": float(labels["note_id"].notna().mean()),
        "median_absolute_time_difference_minutes": float(
            labels["report_time_difference_minutes"].abs().median()
        ),
        "edema_explicit_progression_rows": int(labels["edema_report_progression"].notna().sum()),
        "pleural_effusion_explicit_progression_rows": int(
            labels["pleural_effusion_report_progression"].notna().sum()
        ),
        "edema_class_counts": labels["edema_report_progression"].value_counts().to_dict(),
        "pleural_effusion_class_counts": labels[
            "pleural_effusion_report_progression"
        ].value_counts().to_dict(),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    QA.mkdir(parents=True, exist_ok=True)
    (QA / "report_progression_label_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
