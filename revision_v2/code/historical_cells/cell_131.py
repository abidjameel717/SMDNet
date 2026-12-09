# ============================================================
# R14A — Independent Re-encoded Validation Threshold Selection
# ============================================================

import json
import time
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

start_time = time.time()

# ------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"

PREDICTIONS = REVISION / "Predictions"
TABLES = REVISION / "Tables"
FIGURES = REVISION / "Figures"
LOGS = REVISION / "Logs"

for directory in [PREDICTIONS, TABLES, FIGURES, LOGS]:
    directory.mkdir(parents=True, exist_ok=True)

VAL_FILE = (
    PREDICTIONS /
    "R13C_Validation_Normalized_Predictions.csv"
)

R13_REPORT = (
    LOGS /
    "R13C_Validation_Inference_Report.json"
)

THRESHOLD_FILE = (
    LOGS /
    "R14A_Frozen_Normalized_Thresholds.json"
)

print("=" * 70)
print("R14A — Independent Validation Threshold Selection")
print("=" * 70)

# ------------------------------------------------------------
# 2. Verify completed R13C experiment
# ------------------------------------------------------------

assert VAL_FILE.is_file(), "Validation predictions missing."
assert R13_REPORT.is_file(), "R13C report missing."

r13 = json.loads(R13_REPORT.read_text())

assert r13["complete"] is True
assert r13["successful_videos"] == 3237
assert r13["failed_videos"] == 0
assert r13["training_performed"] is False
assert r13["threshold_selection_performed"] is False
assert r13["test_predictions_modified"] is False

validation = pd.read_csv(VAL_FILE)

assert len(validation) == 3237
assert validation["rel"].is_unique

assert validation["label"].value_counts().to_dict() == {
    0: 72,
    1: 3165
}

score_columns = [
    "Full_SSL_normalized",
    "NoSSL_normalized"
]

assert np.isfinite(
    validation[score_columns].to_numpy()
).all()

assert (
    (validation[score_columns] >= 0) &
    (validation[score_columns] <= 1)
).all().all()

validation_hash = hashlib.sha256(
    VAL_FILE.read_bytes()
).hexdigest()

print("\nValidation integrity: PASSED")
print("Total validation videos:", len(validation))
print("Authentic:", int((validation["label"] == 0).sum()))
print("Manipulated:", int((validation["label"] == 1).sum()))
print("Validation SHA256:", validation_hash)

y = validation["label"].to_numpy(dtype=int)

# ------------------------------------------------------------
# 3. Original frozen thresholds
# ------------------------------------------------------------

original_thresholds = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

# Model-specific tie-breaking policy.
# Primary objective is identical for both models.

tie_breaking = {
    "Full_SSL": [
        "balanced_accuracy",
        "mcc",
        "macro_f1",
        "distance_to_05",
        "threshold"
    ],
    "NoSSL": [
        "balanced_accuracy",
        "macro_f1",
        "mcc",
        "distance_to_05",
        "threshold"
    ]
}

# ------------------------------------------------------------
# 4. Threshold-dependent metrics
# ------------------------------------------------------------

def safe_div(a, b):
    return a / b if b != 0 else 0.0


def evaluate_threshold(y_true, scores, threshold):

    pred = (scores >= threshold).astype(int)

    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tp = int(np.sum((y_true == 1) & (pred == 1)))

    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)

    precision = safe_div(tp, tp + fp)

    accuracy = safe_div(
        tp + tn, tp + tn + fp + fn
    )

    balanced_accuracy = (
        sensitivity + specificity
    ) / 2

    f1_positive = safe_div(
        2 * tp, 2 * tp + fp + fn
    )

    f1_negative = safe_div(
        2 * tn, 2 * tn + fp + fn
    )

    macro_f1 = (
        f1_positive + f1_negative
    ) / 2

    denominator = np.sqrt(
        float(tp + fp) *
        float(tp + fn) *
        float(tn + fp) *
        float(tn + fn)
    )

    mcc = safe_div(
        tp * tn - fp * fn,
        denominator
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "macro_f1": float(macro_f1),
        "mcc": float(mcc),
        "fpr": float(1 - specificity),
        "fnr": float(1 - sensitivity),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "distance_to_05": float(abs(threshold - 0.5))
    }

# ------------------------------------------------------------
# 5. Exhaustive validation-only threshold search
# ------------------------------------------------------------

all_curves = []
comparison_rows = []
selected_thresholds = {}
selection_details = {}

for model in ["Full_SSL", "NoSSL"]:

    print("\n" + "-" * 70)
    print("Selecting threshold:", model)
    print("-" * 70)

    scores = validation[
        f"{model}_normalized"
    ].to_numpy(dtype=float)

    # Every distinct classification boundary.
    # The extra boundary permits an all-negative prediction.

    candidates = np.unique(
        np.concatenate([
            scores,
            [0.0, 0.5, 1.0],
            [np.nextafter(scores.max(), np.inf)],
            [original_thresholds[model]]
        ])
    )

    curve = pd.DataFrame([
        evaluate_threshold(y, scores, t)
        for t in candidates
    ])

    curve.insert(0, "model", model)

    all_curves.append(curve.copy())

    # Deterministic lexicographic tie-breaking.
    # Rounding is used only for metric comparison,
    # not for the stored decision threshold.

    ranked = curve.copy()

    for metric in [
        "balanced_accuracy",
        "macro_f1",
        "mcc",
        "distance_to_05"
    ]:
        ranked[metric] = ranked[metric].round(12)

    ranked = ranked.sort_values(
        by=tie_breaking[model],
        ascending=[False, False, False, True, True],
        kind="mergesort"
    )

    best_index = ranked.index[0]
    best = curve.loc[best_index]

    new_threshold = float(best["threshold"])

    selected_thresholds[model] = new_threshold

    best_ba = float(curve["balanced_accuracy"].max())

    number_of_max_ba_candidates = int(
        np.isclose(
            curve["balanced_accuracy"],
            best_ba,
            atol=1e-12,
            rtol=0
        ).sum()
    )

    assert abs(
        float(best["balanced_accuracy"]) - best_ba
    ) <= 1e-12

    selection_details[model] = {
        "candidate_thresholds": int(len(candidates)),
        "maximum_balanced_accuracy": best_ba,
        "maximum_ba_candidates":
            number_of_max_ba_candidates,
        "tie_breaking": tie_breaking[model],
        "selected_threshold": new_threshold
    }

    # Threshold-independent metrics
    auc = float(roc_auc_score(y, scores))

    ap = float(
        average_precision_score(y, scores)
    )

    brier = float(
        brier_score_loss(y, scores)
    )

    for policy, threshold in [
        ("Original_Frozen", original_thresholds[model]),
        ("Default_0.5", 0.5),
        ("Normalized_Validation_Selected", new_threshold)
    ]:

        metrics = evaluate_threshold(
            y, scores, threshold
        )

        metrics.update({
            "model": model,
            "threshold_policy": policy,
            "roc_auc": auc,
            "average_precision": ap,
            "brier_score": brier,
            "evaluation_partition": "validation",
            "encoding_condition": "normalized"
        })

        comparison_rows.append(metrics)

    print("Candidate thresholds:", len(candidates))
    print("Original threshold:", original_thresholds[model])
    print("Selected threshold:", repr(new_threshold))
    print("Maximum balanced accuracy:", round(best_ba, 6))
    print("ROC-AUC:", round(auc, 6))
    print("Brier score:", round(brier, 6))

# ------------------------------------------------------------
# 6. Save and freeze selected thresholds
# ------------------------------------------------------------

threshold_record = {
    "experiment": "R14A",
    "selection_partition": "validation",
    "encoding_condition": "normalized",
    "validation_videos": 3237,
    "authentic_videos": 72,
    "manipulated_videos": 3165,
    "validation_file": str(VAL_FILE),
    "validation_sha256": validation_hash,
    "objective": "maximum_balanced_accuracy",
    "decision_rule": "score >= threshold",
    "original_thresholds": original_thresholds,
    "normalized_validation_thresholds":
        selected_thresholds,
    "selection_details": selection_details,
    "thresholds_frozen": True,
    "training_performed": False,
    "test_data_loaded": False,
    "test_labels_used": False,
    "test_threshold_optimization": False
}

# Do not silently overwrite previously frozen thresholds.

if THRESHOLD_FILE.exists():

    previous = json.loads(
        THRESHOLD_FILE.read_text()
    )

    assert previous == threshold_record, (
        "Previously frozen thresholds differ. "
        "Inspect before continuing."
    )

    print("\nExisting frozen thresholds verified.")

else:

    temp_file = THRESHOLD_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(threshold_record, indent=2)
    )

    temp_file.replace(THRESHOLD_FILE)

    print("\nNew thresholds successfully frozen.")

# ------------------------------------------------------------
# 7. Save validation comparison tables
# ------------------------------------------------------------

curves = pd.concat(
    all_curves,
    ignore_index=True
)

comparison = pd.DataFrame(comparison_rows)

column_order = [
    "model",
    "threshold_policy",
    "threshold",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "macro_f1",
    "mcc",
    "roc_auc",
    "average_precision",
    "brier_score",
    "fpr",
    "fnr",
    "tn",
    "fp",
    "fn",
    "tp",
    "evaluation_partition",
    "encoding_condition"
]

comparison = comparison[column_order]

curves.to_csv(
    TABLES / "R14A_Validation_Threshold_Search.csv",
    index=False
)

comparison.to_csv(
    TABLES / "R14A_Validation_Threshold_Comparison.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Validation threshold sensitivity figure
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.8),
    sharey=True
)

for ax, model in zip(
    axes, ["Full_SSL", "NoSSL"]
):

    data = curves[
        curves["model"] == model
    ].sort_values("threshold")

    ax.plot(
        data["threshold"],
        data["balanced_accuracy"],
        label="Balanced accuracy",
        linewidth=2
    )

    ax.plot(
        data["threshold"],
        data["sensitivity"],
        label="Sensitivity",
        linewidth=1.4
    )

    ax.plot(
        data["threshold"],
        data["specificity"],
        label="Specificity",
        linewidth=1.4
    )

    ax.axvline(
        original_thresholds[model],
        linestyle="--",
        color="black",
        linewidth=1.3,
        label="Original threshold"
    )

    ax.axvline(
        selected_thresholds[model],
        linestyle=":",
        color="red",
        linewidth=2,
        label="Validation-selected threshold"
    )

    ax.set_title(model)
    ax.set_xlabel("Decision threshold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Performance")

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9
)

fig.tight_layout(rect=[0, 0.13, 1, 1])

fig.savefig(
    FIGURES / "Figure_R14A_Validation_Threshold_Selection.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "Figure_R14A_Validation_Threshold_Selection.pdf",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 9. Final report
# ------------------------------------------------------------

report = {
    **threshold_record,
    "runtime_seconds": time.time() - start_time,
    "comparison": comparison.to_dict(orient="records"),
    "completed_successfully": True
}

(LOGS / "R14A_Threshold_Selection_Report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("R14A FINAL RESULTS")
print("=" * 70)

display_columns = [
    "model",
    "threshold_policy",
    "threshold",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "macro_f1",
    "mcc",
    "roc_auc",
    "tn",
    "fp",
    "fn",
    "tp"
]

print(
    comparison[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\nFrozen thresholds:")

for model, threshold in selected_thresholds.items():

    print(
        f"{model}: "
        f"{original_thresholds[model]:.12f} "
        f"-> {threshold:.12f}"
    )

print("\nThreshold file:", THRESHOLD_FILE)

print(
    "Runtime:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nR14A COMPLETED SUCCESSFULLY")
print("Thresholds selected exclusively on validation data.")
print("Thresholds frozen before test evaluation.")
print("No test data loaded.")
print("No model retraining performed.")
print("Ready for R14B.")