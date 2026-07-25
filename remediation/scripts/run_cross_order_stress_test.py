"""Apply forward-trained heads to reversed and corrupted temporal inputs.

Unlike the representation comparator (which retrains an identical head for
each representation), this stress test freezes each forward-trained head and
its forward development-set normalization. Reversed inputs are evaluated both
against unchanged labels and against direction-inverted labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from statsmodels.stats.multitest import multipletests


PROJECT = Path(__file__).resolve().parents[2]
REMEDIATION = PROJECT / "remediation_20260725"
RESTRICTED = PROJECT / "data" / "restricted"
COMPARATOR_RESTRICTED = REMEDIATION / "data" / "restricted"
RESULTS = REMEDIATION / "results"
QA = REMEDIATION / "qa"
sys.path.insert(0, str(REMEDIATION / "scripts"))

from run_comparator_analysis import (  # noqa: E402
    BOOTSTRAP_REPLICATES,
    CLASS_TO_INT,
    SEEDS,
    clustered_bootstrap_metrics,
    fit_head,
    logits_for,
    lookup_matrix,
    macro_auc,
    metric_values,
    pairwise_bootstrap,
    softmax,
)


def main() -> None:
    original = np.load(RESTRICTED / "biovilt_pair_embeddings.npz")
    original_matrix = original["embedding"].astype(np.float32)
    original_lookup = {
        str(value): index for index, value in enumerate(original["pair_key"])
    }
    comparator = np.load(
        COMPARATOR_RESTRICTED / "temporal_comparator_embeddings.npz"
    )
    comparator_lookup = {
        str(value): index for index, value in enumerate(comparator["pair_key"])
    }
    alternative_matrices = {
        mode: comparator[mode].astype(np.float32)
        for mode in ["prior_only", "reversed", "shuffled_prior"]
    }
    weak = pd.read_parquet(RESTRICTED / "weak_pairs_report_labeled.parquet")
    clinical = pd.read_parquet(
        RESTRICTED / "clinical_pairs_all.parquet", columns=["subject_id"]
    )
    weak = weak.loc[
        ~weak["subject_id"].astype(int).isin(
            set(clinical["subject_id"].astype(int))
        )
    ].copy()
    expert = pd.read_parquet(RESTRICTED / "expert_pairs.parquet")

    seed_rows: list[dict[str, object]] = []
    ensemble_rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    for target_index, (target, weak_label, expert_label) in enumerate(
        [
            ("edema", "edema_report_progression", "edema_progression"),
            (
                "pleural_effusion",
                "pleural_effusion_report_progression",
                "pleural_effusion_progression",
            ),
        ]
    ):
        labelled = weak.loc[weak[weak_label].notna()].copy()
        labelled["y"] = labelled[weak_label].map(CLASS_TO_INT).astype(int)
        development = labelled.loc[
            labelled["partition"].eq("development")
        ].copy()
        validation = labelled.loc[
            labelled["partition"].eq("validation")
        ].copy()
        test = expert.loc[expert[expert_label].notna()].copy().reset_index(drop=True)
        test["y"] = test[expert_label].map(CLASS_TO_INT).astype(int)
        y = test["y"].to_numpy(dtype=int)
        y_inverted = 2 - y

        raw_development = lookup_matrix(
            development, original_matrix, original_lookup
        )
        raw_validation = lookup_matrix(
            validation, original_matrix, original_lookup
        )
        raw_test = lookup_matrix(test, original_matrix, original_lookup)
        mean = raw_development.mean(axis=0).astype(np.float32)
        scale = raw_development.std(axis=0).astype(np.float32)
        scale[scale < 1e-6] = 1.0

        def transform(value: np.ndarray) -> np.ndarray:
            return ((value - mean) / scale).astype(np.float32)

        x_development = transform(raw_development)
        x_validation = transform(raw_validation)
        test_inputs = {
            "forward_original": transform(raw_test),
            "forward_head_on_prior_only": transform(
                lookup_matrix(
                    test,
                    alternative_matrices["prior_only"],
                    comparator_lookup,
                )
            ),
            "forward_head_on_reversed_keep_labels": transform(
                lookup_matrix(
                    test,
                    alternative_matrices["reversed"],
                    comparator_lookup,
                )
            ),
            "forward_head_on_reversed_invert_labels": transform(
                lookup_matrix(
                    test,
                    alternative_matrices["reversed"],
                    comparator_lookup,
                )
            ),
            "forward_head_on_shuffled_prior": transform(
                lookup_matrix(
                    test,
                    alternative_matrices["shuffled_prior"],
                    comparator_lookup,
                )
            ),
        }
        probabilities_by_condition: dict[str, list[np.ndarray]] = {
            condition: [] for condition in test_inputs
        }
        for seed in SEEDS:
            model, fit = fit_head(
                x_development,
                development["y"].to_numpy(dtype=np.int64),
                x_validation,
                validation["y"].to_numpy(dtype=np.int64),
                seed,
            )
            for condition, x_test in test_inputs.items():
                probability = softmax(
                    logits_for(model, x_test),
                    temperature=float(fit["temperature"]),
                )
                probabilities_by_condition[condition].append(probability)
                evaluation_y = (
                    y_inverted
                    if condition
                    == "forward_head_on_reversed_invert_labels"
                    else y
                )
                for metric, value in metric_values(
                    evaluation_y, probability
                ).items():
                    seed_rows.append(
                        {
                            "target": target,
                            "condition": condition,
                            "seed": seed,
                            "metric": metric,
                            "value": value,
                            "best_epoch": fit["best_epoch"],
                            "temperature": fit["temperature"],
                            "normalization": "forward_development_only",
                            "head": "forward_trained_frozen_at_test",
                        }
                    )

        ensembles = {
            condition: np.mean(values, axis=0)
            for condition, values in probabilities_by_condition.items()
        }
        for condition_index, (condition, probability) in enumerate(
            ensembles.items()
        ):
            evaluation_y = (
                y_inverted
                if condition == "forward_head_on_reversed_invert_labels"
                else y
            )
            ci = clustered_bootstrap_metrics(
                test,
                evaluation_y,
                probability,
                seed=SEEDS[0] + target_index * 100 + condition_index,
            )
            for metric, value in metric_values(
                evaluation_y, probability
            ).items():
                low = high = np.nan
                if metric in ci:
                    low, high = ci[metric]
                ensemble_rows.append(
                    {
                        "target": target,
                        "condition": condition,
                        "metric": metric,
                        "value": value,
                        "ci_low": low,
                        "ci_high": high,
                        "ci_method": (
                            "subject_clustered_bootstrap"
                            if metric in ci
                            else "not_computed"
                        ),
                        "seeds_ensembled": len(SEEDS),
                        "expert_n": int(len(test)),
                    }
                )
        reference = ensembles["forward_original"]
        for condition_index, condition in enumerate(
            [
                "forward_head_on_prior_only",
                "forward_head_on_reversed_keep_labels",
                "forward_head_on_reversed_invert_labels",
                "forward_head_on_shuffled_prior",
            ],
            start=1,
        ):
            evaluation_y = (
                y_inverted
                if condition == "forward_head_on_reversed_invert_labels"
                else y
            )
            # For inverted-label evaluation, the reference probabilities are
            # class-inverted so both values correspond to their temporal order.
            reference_probability = (
                reference[:, ::-1]
                if condition == "forward_head_on_reversed_invert_labels"
                else reference
            )
            bootstrap = pairwise_bootstrap(
                test,
                evaluation_y,
                reference_probability,
                ensembles[condition],
                seed=SEEDS[0] + target_index * 1000 + condition_index,
            )
            difference_rows.append(
                {
                    "target": target,
                    "reference": (
                        "forward_original_class_inverted"
                        if condition
                        == "forward_head_on_reversed_invert_labels"
                        else "forward_original"
                    ),
                    "condition": condition,
                    "macro_auroc_reference_minus_stress": (
                        macro_auc(evaluation_y, reference_probability)
                        - macro_auc(evaluation_y, ensembles[condition])
                    ),
                    "ci_low": bootstrap["ci_low"],
                    "ci_high": bootstrap["ci_high"],
                    "p_value": bootstrap["p_value"],
                    "valid_bootstrap_replicates": bootstrap[
                        "valid_replicates"
                    ],
                }
            )

    seed_frame = pd.DataFrame(seed_rows)
    ensemble_frame = pd.DataFrame(ensemble_rows)
    difference_frame = pd.DataFrame(difference_rows)
    difference_frame["p_holm"] = multipletests(
        difference_frame["p_value"], method="holm"
    )[1]
    difference_frame["p_fdr_bh"] = multipletests(
        difference_frame["p_value"], method="fdr_bh"
    )[1]
    seed_frame.to_csv(
        RESULTS / "cross_order_stress_seed_metrics.csv", index=False
    )
    ensemble_frame.to_csv(
        RESULTS / "cross_order_stress_ensemble_metrics.csv", index=False
    )
    difference_frame.to_csv(
        RESULTS / "cross_order_stress_differences.csv", index=False
    )
    audit = {
        "status": "PASS",
        "seeds": SEEDS,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "head_training": (
            "Forward paired embeddings only; head, temperature, and forward "
            "development normalization frozen before stress inputs."
        ),
        "reversed_evaluations": {
            "keep_labels": "Tests whether forward predictions survive order reversal.",
            "invert_labels": (
                "Tests whether predictions correctly reverse improving and "
                "worsening semantics; stable remains stable."
            ),
        },
        "expert_labels_used_for_training_or_selection": False,
        "clinical_subjects_excluded_from_training": True,
    }
    (QA / "cross_order_stress_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    checks = {
        "five_seeds_per_condition_metric": bool(
            seed_frame.groupby(["target", "condition", "metric"])["seed"]
            .nunique()
            .eq(len(SEEDS))
            .all()
        ),
        "all_metrics_finite": bool(np.isfinite(seed_frame["value"]).all()),
        "adjusted_p_values_bounded": bool(
            difference_frame[["p_holm", "p_fdr_bh"]]
            .ge(0)
            .all(axis=None)
            and difference_frame[["p_holm", "p_fdr_bh"]]
            .le(1)
            .all(axis=None)
        ),
    }
    (QA / "cross_order_stress_assertions.json").write_text(
        json.dumps(
            {
                "status": "PASS" if all(checks.values()) else "FAIL",
                "checks": checks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not all(checks.values()):
        raise RuntimeError(f"Cross-order checks failed: {checks}")
    print(
        ensemble_frame.loc[
            ensemble_frame["metric"].eq("macro_auroc")
        ].to_string(index=False),
        flush=True,
    )
    print(difference_frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
