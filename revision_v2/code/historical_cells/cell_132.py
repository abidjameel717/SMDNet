# ============================================================
# R14B — Independent Test Evaluation of Frozen Thresholds
# ============================================================

import json
import time
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

start_time = time.time()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"

LOGS = REVISION / "Logs"
TABLES = REVISION / "Tables"
FIGURES = REVISION / "Figures"
PREDICTIONS = REVISION / "Predictions"

for directory in [
    LOGS, TABLES, FIGURES, PREDICTIONS
]:
    directory.mkdir(parents=True, exist_ok=True)

THRESHOLD_FILE = (
    LOGS / "R14A_Frozen_Normalized_Thresholds.json"
)

VAL_FILE = (
    PREDICTIONS /
    "R13C_Validation_Normalized_Predictions.csv"
)

TEST_FILE = (
    PROJECT /
    "12_Full_Test_Codec_Normalization/Tables/"
    "Cell56_paired_video_predictions.csv"
)

print("=" * 70)
print("R14B — Independent Test Evaluation")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify frozen thresholds BEFORE loading test data
# ------------------------------------------------------------

assert THRESHOLD_FILE.is_file()
assert VAL_FILE.is_file()

frozen = json.loads(THRESHOLD_FILE.read_text())

assert frozen["thresholds_frozen"] is True
assert frozen["selection_partition"] == "validation"
assert frozen["validation_videos"] == 3237
assert frozen["test_labels_used"] is False
assert frozen["test_data_loaded"] is False
assert frozen["test_threshold_optimization"] is False

validation_hash = hashlib.sha256(
    VAL_FILE.read_bytes()
).hexdigest()

assert validation_hash == frozen["validation_sha256"]

threshold_hash = hashlib.sha256(
    THRESHOLD_FILE.read_bytes()
).hexdigest()

original_thresholds = frozen["original_thresholds"]

new_thresholds = frozen[
    "normalized_validation_thresholds"
]

assert set(original_thresholds) == {
    "Full_SSL", "NoSSL"
}

assert set(new_thresholds) == {
    "Full_SSL", "NoSSL"
}

print("\nFrozen threshold integrity: PASSED")

for model in ["Full_SSL", "NoSSL"]:
    print(
        model,
        "| Original:", original_thresholds[model],
        "| Adjusted:", new_thresholds[model]
    )

# ------------------------------------------------------------
# 3. Load independent test predictions
# ------------------------------------------------------------

assert TEST_FILE.is_file()

test_hash = hashlib.sha256(
    TEST_FILE.read_bytes()
).hexdigest()

test = pd.read_csv(TEST_FILE)

validation = pd.read_csv(VAL_FILE)

assert len(test) == 3174
assert test["rel"].is_unique

assert test["label"].value_counts().to_dict() == {
    0: 72,
    1: 3102
}

def normalize_path(path):
    return str(path).replace("\\", "/").strip().lstrip("./")

test_paths = set(
    test["rel"].map(normalize_path)
)

validation_paths = set(
    validation["rel"].map(normalize_path)
)

assert len(test_paths) == 3174
assert len(validation_paths) == 3237

assert test_paths.isdisjoint(validation_paths), (
    "Validation-test path overlap detected."
)

score_columns = [
    "Full_SSL_original",
    "Full_SSL_normalized",
    "NoSSL_original",
    "NoSSL_normalized"
]

assert np.isfinite(
    test[score_columns].to_numpy()
).all()

assert (
    (test[score_columns] >= 0) &
    (test[score_columns] <= 1)
).all().all()

y = test["label"].to_numpy(dtype=int)

print("\nTest integrity: PASSED")
print("Test videos:", len(test))
print("Authentic:", int((y == 0).sum()))
print("Manipulated:", int((y == 1).sum()))
print("Validation-test path overlap: 0")

# ------------------------------------------------------------
# 4. Expected calibration error
# ------------------------------------------------------------

def expected_calibration_error(
    y_true, scores, n_bins=10
):

    edges = np.linspace(0, 1, n_bins + 1)

    bin_ids = np.clip(
        np.digitize(scores, edges[1:-1]),
        0,
        n_bins - 1
    )

    ece = 0.0

    for b in range(n_bins):

        mask = bin_ids == b

        if mask.any():

            observed = y_true[mask].mean()
            predicted = scores[mask].mean()

            ece += (
                mask.mean() *
                abs(observed - predicted)
            )

    return float(ece)

# ------------------------------------------------------------
# 5. Evaluation function
# ------------------------------------------------------------

def evaluate(y_true, scores, threshold):

    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)

    sensitivity = tp / (tp + fn)

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(
            precision_score(
                y_true, pred, zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, pred,
                average="macro",
                zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, pred)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "brier_score": float(
            brier_score_loss(y_true, scores)
        ),
        "ece_10": expected_calibration_error(
            y_true, scores, 10
        ),
        "ece_20": expected_calibration_error(
            y_true, scores, 20
        ),
        "fpr": float(1 - specificity),
        "fnr": float(1 - sensitivity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }, pred

# ------------------------------------------------------------
# 6. Evaluate five predefined conditions
# ------------------------------------------------------------

records = []

video_results = test.copy()

for model in ["Full_SSL", "NoSSL"]:

    conditions = [
        (
            "C1_Original_Frozen",
            "original",
            original_thresholds[model]
        ),
        (
            "C2_Normalized_Frozen",
            "normalized",
            original_thresholds[model]
        ),
        (
            "C3_Normalized_Default",
            "normalized",
            0.5
        ),
        (
            "C4_Normalized_Adjusted",
            "normalized",
            new_thresholds[model]
        ),
        (
            "C5_Original_Adjusted",
            "original",
            new_thresholds[model]
        )
    ]

    for condition, encoding, threshold in conditions:

        scores = test[
            f"{model}_{encoding}"
        ].to_numpy(dtype=float)

        metrics, pred = evaluate(
            y, scores, threshold
        )

        metrics.update({
            "model": model,
            "condition": condition,
            "encoding": encoding,
            "evaluation_partition": "test",
            "videos": len(y)
        })

        records.append(metrics)

        video_results[
            f"{model}_{condition}_prediction"
        ] = pred

results = pd.DataFrame(records)

assert len(results) == 10

# ------------------------------------------------------------
# 7. Verify original reported confusion matrices
# ------------------------------------------------------------

expected_confusion = {
    ("Full_SSL", "C1_Original_Frozen"):
        (72, 0, 7, 3095),

    ("Full_SSL", "C2_Normalized_Frozen"):
        (72, 0, 705, 2397),

    ("NoSSL", "C1_Original_Frozen"):
        (72, 0, 1, 3101),

    ("NoSSL", "C2_Normalized_Frozen"):
        (72, 0, 762, 2340)
}

for (model, condition), expected in (
    expected_confusion.items()
):

    row = results[
        (results["model"] == model) &
        (results["condition"] == condition)
    ].iloc[0]

    observed = tuple(
        int(row[k])
        for k in ["tn", "fp", "fn", "tp"]
    )

    assert observed == expected, (
        f"Original result mismatch: "
        f"{model}, {condition}, {observed}"
    )

print("\nOriginal reported confusion matrices: VERIFIED")

# Threshold-independent metrics must remain unchanged
# for conditions using the same prediction scores.

for (model, encoding), group in results.groupby(
    ["model", "encoding"]
):

    for metric in [
        "roc_auc",
        "average_precision",
        "brier_score",
        "ece_10",
        "ece_20"
    ]:

        assert np.allclose(
            group[metric],
            group[metric].iloc[0],
            atol=1e-12,
            rtol=0
        )

print("Threshold-independent metrics: VERIFIED")

# ------------------------------------------------------------
# 8. Quantify recovery after threshold adjustment
# ------------------------------------------------------------

recovery_rows = []

for model in ["Full_SSL", "NoSSL"]:

    subset = results[
        results["model"] == model
    ].set_index("condition")

    original = subset.loc[
        "C1_Original_Frozen"
    ]

    normalized = subset.loc[
        "C2_Normalized_Frozen"
    ]

    adjusted = subset.loc[
        "C4_Normalized_Adjusted"
    ]

    original_ba = original["balanced_accuracy"]
    normalized_ba = normalized["balanced_accuracy"]
    adjusted_ba = adjusted["balanced_accuracy"]

    degradation = original_ba - normalized_ba
    improvement = adjusted_ba - normalized_ba

    recovery_fraction = (
        improvement / degradation
        if degradation > 0
        else np.nan
    )

    recovery_rows.append({
        "model": model,
        "original_threshold":
            original_thresholds[model],
        "adjusted_threshold":
            new_thresholds[model],
        "original_balanced_accuracy":
            original_ba,
        "normalized_frozen_balanced_accuracy":
            normalized_ba,
        "normalized_adjusted_balanced_accuracy":
            adjusted_ba,
        "encoding_ba_loss_pp":
            100 * degradation,
        "threshold_adjustment_ba_gain_pp":
            100 * improvement,
        "remaining_ba_gap_pp":
            100 * (original_ba - adjusted_ba),
        "ba_loss_recovered_percent":
            100 * recovery_fraction,
        "sensitivity_gain_pp":
            100 * (
                adjusted["sensitivity"] -
                normalized["sensitivity"]
            ),
        "specificity_change_pp":
            100 * (
                adjusted["specificity"] -
                normalized["specificity"]
            ),
        "additional_manipulations_detected":
            int(adjusted["tp"] - normalized["tp"]),
        "additional_false_positives":
            int(adjusted["fp"] - normalized["fp"])
    })

recovery = pd.DataFrame(recovery_rows)

# ------------------------------------------------------------
# 9. Save all numerical outputs
# ------------------------------------------------------------

results.to_csv(
    TABLES / "R14B_Test_Threshold_Comparison.csv",
    index=False
)

recovery.to_csv(
    TABLES / "R14B_Threshold_Recovery_Analysis.csv",
    index=False
)

video_results.to_csv(
    PREDICTIONS /
    "R14B_Test_Predictions_All_Threshold_Policies.csv",
    index=False
)

# ------------------------------------------------------------
# 10. Publication figure
# ------------------------------------------------------------

conditions = [
    "C1_Original_Frozen",
    "C2_Normalized_Frozen",
    "C4_Normalized_Adjusted"
]

labels = [
    "Original\nfrozen",
    "Re-encoded\nfrozen",
    "Re-encoded\nadjusted"
]

metrics = [
    ("balanced_accuracy", "Balanced accuracy"),
    ("sensitivity", "Sensitivity"),
    ("specificity", "Specificity"),
    ("macro_f1", "Macro-F1")
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8)
)

x = np.arange(len(conditions))
width = 0.34

for ax, (metric, title) in zip(
    axes.ravel(), metrics
):

    for j, model in enumerate(
        ["Full_SSL", "NoSSL"]
    ):

        subset = results[
            results["model"] == model
        ].set_index("condition")

        values = [
            100 * subset.loc[c, metric]
            for c in conditions
        ]

        bars = ax.bar(
            x + (j - 0.5) * width,
            values,
            width,
            label=model,
            color=["#2563eb", "#e69532"][j],
            edgecolor="black",
            linewidth=0.4
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
            padding=2
        )

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

handles, legend_labels = (
    axes[0, 0].get_legend_handles_labels()
)

fig.legend(
    handles,
    legend_labels,
    loc="lower center",
    ncol=2,
    frameon=False
)

fig.tight_layout(
    rect=[0, 0.06, 1, 1]
)

fig.savefig(
    FIGURES /
    "Figure_R14B_Independent_Threshold_Evaluation.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES /
    "Figure_R14B_Independent_Threshold_Evaluation.pdf",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 11. Verify immutable inputs
# ------------------------------------------------------------

assert hashlib.sha256(
    TEST_FILE.read_bytes()
).hexdigest() == test_hash

assert hashlib.sha256(
    THRESHOLD_FILE.read_bytes()
).hexdigest() == threshold_hash

assert hashlib.sha256(
    VAL_FILE.read_bytes()
).hexdigest() == validation_hash

# ------------------------------------------------------------
# 12. Save final experimental report
# ------------------------------------------------------------

report = {
    "experiment": "R14B",
    "test_videos": 3174,
    "authentic_videos": 72,
    "manipulated_videos": 3102,
    "validation_videos": 3237,
    "validation_test_path_overlap": 0,
    "threshold_selection_partition": "validation",
    "thresholds_frozen_before_test_evaluation": True,
    "original_thresholds": original_thresholds,
    "adjusted_thresholds": new_thresholds,
    "threshold_file_sha256": threshold_hash,
    "validation_file_sha256": validation_hash,
    "test_file_sha256": test_hash,
    "original_confusion_matrices_verified": True,
    "threshold_independent_metrics_verified": True,
    "test_threshold_optimization": False,
    "test_predictions_modified": False,
    "training_performed": False,
    "new_inference_performed": False,
    "runtime_seconds": time.time() - start_time,
    "completed_successfully": True,
    "results": results.to_dict(orient="records"),
    "recovery": recovery.to_dict(orient="records")
}

(LOGS / "R14B_Independent_Test_Report.json").write_text(
    json.dumps(report, indent=2, allow_nan=False)
)

# ------------------------------------------------------------
# 13. Display final results
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R14B FINAL TEST RESULTS")
print("=" * 70)

display_columns = [
    "model",
    "condition",
    "threshold",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "macro_f1",
    "mcc",
    "roc_auc",
    "brier_score",
    "tn",
    "fp",
    "fn",
    "tp"
]

print(
    results[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("THRESHOLD RECOVERY ANALYSIS")
print("=" * 70)

print(
    recovery.round(6).to_string(index=False)
)

print(
    "\nRuntime:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nR14B COMPLETED SUCCESSFULLY")
print("Original results preserved.")
print("Frozen validation thresholds evaluated.")
print("No test threshold optimization performed.")
print("No model retraining or new inference.")
print("Ready for R14C.")