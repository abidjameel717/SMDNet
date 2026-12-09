# ============================================================
# R14C — Source-Clustered Paired Bootstrap Analysis
# ============================================================

import json
import time
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

start_time = time.time()

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"

TABLES = REVISION / "Tables"
FIGURES = REVISION / "Figures"
LOGS = REVISION / "Logs"
PREDICTIONS = REVISION / "Predictions"

for directory in [TABLES, FIGURES, LOGS]:
    directory.mkdir(parents=True, exist_ok=True)

N_BOOT = 2000
SEED = 42

PRED_FILE = (
    PREDICTIONS /
    "R14B_Test_Predictions_All_Threshold_Policies.csv"
)

SPLIT_FILE = (
    PROJECT / "02_Splits" /
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

THRESHOLD_FILE = (
    LOGS / "R14A_Frozen_Normalized_Thresholds.json"
)

R14B_REPORT = (
    LOGS / "R14B_Independent_Test_Report.json"
)

print("=" * 70)
print("R14C — Source-Clustered Paired Bootstrap")
print("=" * 70)

# ------------------------------------------------------------
# 1. Verify previous experiment
# ------------------------------------------------------------

for path in [
    PRED_FILE,
    SPLIT_FILE,
    THRESHOLD_FILE,
    R14B_REPORT
]:
    assert path.is_file(), f"Missing: {path}"

r14b = json.loads(R14B_REPORT.read_text())

assert r14b["completed_successfully"] is True
assert r14b["test_threshold_optimization"] is False
assert r14b["original_confusion_matrices_verified"] is True

threshold_hash = hashlib.sha256(
    THRESHOLD_FILE.read_bytes()
).hexdigest()

assert threshold_hash == r14b["threshold_file_sha256"]

frozen = json.loads(THRESHOLD_FILE.read_text())

pred_hash = hashlib.sha256(
    PRED_FILE.read_bytes()
).hexdigest()

test = pd.read_csv(PRED_FILE)

assert len(test) == 3174
assert test["label"].value_counts().to_dict() == {
    0: 72,
    1: 3102
}

# ------------------------------------------------------------
# 2. Recover source identity metadata
# ------------------------------------------------------------

def normalize_path(path):

    path = str(path).replace("\\", "/").strip()

    categories = [
        "RealVideo-RealAudio",
        "RealVideo-FakeAudio",
        "FakeVideo-RealAudio",
        "FakeVideo-FakeAudio"
    ]

    parts = path.split("/")

    for i, part in enumerate(parts):
        if part in categories:
            return "/".join(parts[i:])

    return path.lstrip("./")


split = pd.read_csv(SPLIT_FILE)

metadata = split[
    split["split"].astype(str).str.lower() == "test"
].copy()

metadata["join_path"] = metadata[
    "relative_path"
].map(normalize_path)

test["join_path"] = test["rel"].map(normalize_path)

assert test["join_path"].is_unique
assert metadata["join_path"].is_unique

required = [
    "join_path",
    "source_key_metadata",
    "binary_label"
]

metadata = metadata[required]

test = test.drop(
    columns=["source_key_metadata", "binary_label"],
    errors="ignore"
)

test = test.merge(
    metadata,
    on="join_path",
    how="left",
    validate="one_to_one"
)

assert len(test) == 3174

assert test["source_key_metadata"].notna().all()

assert (
    test["label"] == test["binary_label"]
).all()

assert (
    test["source_key_metadata"]
    .astype(str).str.strip() != ""
).all()

clusters = sorted(
    test["source_key_metadata"].unique()
)

n_clusters = len(clusters)

assert n_clusters == 75, (
    f"Expected 75 source clusters, found {n_clusters}"
)

cluster_index = {
    source: i
    for i, source in enumerate(clusters)
}

group = test["source_key_metadata"].map(
    cluster_index
).to_numpy(dtype=int)

y = test["label"].to_numpy(dtype=int)

print("\nTest videos:", len(test))
print("Source identity clusters:", n_clusters)
print("Bootstrap repetitions:", N_BOOT)
print("Random seed:", SEED)
print("Metadata alignment: PASSED")

# ------------------------------------------------------------
# 3. Define fixed evaluation conditions
# ------------------------------------------------------------

models = ["Full_SSL", "NoSSL"]

conditions = [
    "C1_Original_Frozen",
    "C2_Normalized_Frozen",
    "C3_Normalized_Default",
    "C4_Normalized_Adjusted",
    "C5_Original_Adjusted"
]

keys = [
    (model, condition)
    for model in models
    for condition in conditions
]

metric_names = [
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "macro_f1",
    "mcc"
]

# ------------------------------------------------------------
# 4. Source-level confusion matrices
# ------------------------------------------------------------

cluster_confusions = {}

for model, condition in keys:

    column = f"{model}_{condition}_prediction"

    assert column in test.columns

    pred = test[column].to_numpy(dtype=int)

    assert set(np.unique(pred)).issubset({0, 1})

    encoding = (
        "original"
        if condition in [
            "C1_Original_Frozen",
            "C5_Original_Adjusted"
        ]
        else "normalized"
    )

    if condition in [
        "C1_Original_Frozen",
        "C2_Normalized_Frozen"
    ]:
        threshold = frozen["original_thresholds"][model]

    elif condition == "C3_Normalized_Default":
        threshold = 0.5

    else:
        threshold = frozen[
            "normalized_validation_thresholds"
        ][model]

    expected = (
        test[f"{model}_{encoding}"].to_numpy()
        >= threshold
    ).astype(int)

    assert np.array_equal(pred, expected), (
        f"Prediction mismatch: {model}, {condition}"
    )

    cm = np.zeros((n_clusters, 4), dtype=float)

    masks = [
        (y == 0) & (pred == 0),
        (y == 0) & (pred == 1),
        (y == 1) & (pred == 0),
        (y == 1) & (pred == 1)
    ]

    for j, mask in enumerate(masks):

        cm[:, j] = np.bincount(
            group[mask],
            minlength=n_clusters
        )

    assert cm.sum() == 3174

    cluster_confusions[(model, condition)] = cm

print("Frozen classification decisions: VERIFIED")

# ------------------------------------------------------------
# 5. Shared paired bootstrap samples
# ------------------------------------------------------------

rng = np.random.default_rng(SEED)

weights = rng.multinomial(
    n_clusters,
    np.full(n_clusters, 1 / n_clusters),
    size=N_BOOT
)

# Every condition uses exactly the same source draws.

def divide(a, b):

    return np.divide(
        a,
        b,
        out=np.zeros_like(a, dtype=float),
        where=b != 0
    )


def metrics_from_cm(cm):

    tn, fp, fn, tp = np.asarray(
        cm, dtype=float
    ).T

    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    accuracy = divide(
        tp + tn, tn + fp + fn + tp
    )

    ba = (sensitivity + specificity) / 2

    macro_f1 = (
        divide(2 * tp, 2 * tp + fp + fn)
        +
        divide(2 * tn, 2 * tn + fp + fn)
    ) / 2

    mcc = divide(
        tp * tn - fp * fn,
        np.sqrt(
            (tp + fp) *
            (tp + fn) *
            (tn + fp) *
            (tn + fn)
        )
    )

    valid = (
        (tp + fn > 0) &
        (tn + fp > 0)
    )

    values = np.column_stack([
        accuracy,
        ba,
        sensitivity,
        specificity,
        macro_f1,
        mcc
    ])

    values[~valid] = np.nan

    return values


point = {}
boot = {}

for key in keys:

    cm = cluster_confusions[key]

    point[key] = metrics_from_cm(
        cm.sum(axis=0, keepdims=True)
    )[0]

    boot[key] = metrics_from_cm(
        weights @ cm
    )

# Verify point estimates against R14B results.

reference = pd.DataFrame(
    r14b["results"]
).set_index(["model", "condition"])

for key in keys:

    expected = reference.loc[
        key, metric_names
    ].to_numpy(dtype=float)

    assert np.allclose(
        point[key],
        expected,
        atol=1e-12,
        rtol=0
    )

print("R14B point estimates: VERIFIED")

# ------------------------------------------------------------
# 6. Confidence interval helper
# ------------------------------------------------------------

def summarize(point_value, samples):

    samples = np.asarray(samples)

    valid = samples[np.isfinite(samples)]

    assert len(valid) >= 0.95 * N_BOOT

    lower, upper = np.percentile(
        valid, [2.5, 97.5]
    )

    return {
        "estimate": float(point_value),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "bootstrap_valid": int(len(valid)),
        "bootstrap_invalid":
            int(N_BOOT - len(valid))
    }

# ------------------------------------------------------------
# 7. Condition-specific confidence intervals
# ------------------------------------------------------------

ci_rows = []

for model, condition in keys:

    key = (model, condition)

    for j, metric in enumerate(metric_names):

        row = {
            "model": model,
            "condition": condition,
            "metric": metric
        }

        row.update(
            summarize(
                point[key][j],
                boot[key][:, j]
            )
        )

        ci_rows.append(row)

ci_table = pd.DataFrame(ci_rows)

# ------------------------------------------------------------
# 8. Paired within-model comparisons
# ------------------------------------------------------------

comparisons = [
    (
        "Threshold_Adjustment",
        "C4_Normalized_Adjusted",
        "C2_Normalized_Frozen"
    ),
    (
        "Remaining_Encoding_Effect",
        "C4_Normalized_Adjusted",
        "C1_Original_Frozen"
    ),
    (
        "Adjusted_vs_Default",
        "C4_Normalized_Adjusted",
        "C3_Normalized_Default"
    ),
    (
        "Original_Threshold_Transfer",
        "C5_Original_Adjusted",
        "C1_Original_Frozen"
    )
]

effect_rows = []

for model in models:

    for comparison, condition_a, condition_b in comparisons:

        a = (model, condition_a)
        b = (model, condition_b)

        for j, metric in enumerate(metric_names):

            row = {
                "model": model,
                "comparison": comparison,
                "metric": metric,
                "condition_a": condition_a,
                "condition_b": condition_b
            }

            row.update(
                summarize(
                    point[a][j] - point[b][j],
                    boot[a][:, j] - boot[b][:, j]
                )
            )

            effect_rows.append(row)

effects = pd.DataFrame(effect_rows)

# ------------------------------------------------------------
# 9. Paired between-model comparisons
# ------------------------------------------------------------

model_rows = []

for condition in conditions:

    a = ("Full_SSL", condition)
    b = ("NoSSL", condition)

    for j, metric in enumerate(metric_names):

        row = {
            "comparison": "Full_SSL_minus_NoSSL",
            "condition": condition,
            "metric": metric
        }

        row.update(
            summarize(
                point[a][j] - point[b][j],
                boot[a][:, j] - boot[b][:, j]
            )
        )

        model_rows.append(row)

# Difference in threshold-adjustment benefit.

a1 = ("Full_SSL", "C4_Normalized_Adjusted")
a0 = ("Full_SSL", "C2_Normalized_Frozen")

b1 = ("NoSSL", "C4_Normalized_Adjusted")
b0 = ("NoSSL", "C2_Normalized_Frozen")

for j, metric in enumerate(metric_names):

    point_diff = (
        (point[a1][j] - point[a0][j])
        -
        (point[b1][j] - point[b0][j])
    )

    boot_diff = (
        (boot[a1][:, j] - boot[a0][:, j])
        -
        (boot[b1][:, j] - boot[b0][:, j])
    )

    row = {
        "comparison": "Difference_in_Adjustment_Benefit",
        "condition": "C4_minus_C2",
        "metric": metric
    }

    row.update(
        summarize(point_diff, boot_diff)
    )

    model_rows.append(row)

model_effects = pd.DataFrame(model_rows)

# ------------------------------------------------------------
# 10. Source cluster composition
# ------------------------------------------------------------

composition = (
    test.groupby("source_key_metadata")
    .agg(
        total_videos=("label", "size"),
        authentic_videos=(
            "label", lambda x: int((x == 0).sum())
        ),
        manipulated_videos=(
            "label", lambda x: int((x == 1).sum())
        )
    )
    .reset_index()
)

# ------------------------------------------------------------
# 11. Save statistical tables
# ------------------------------------------------------------

ci_table.to_csv(
    TABLES / "R14C_Clustered_Metric_CI.csv",
    index=False
)

effects.to_csv(
    TABLES / "R14C_Paired_Threshold_Effects.csv",
    index=False
)

model_effects.to_csv(
    TABLES / "R14C_Paired_Model_Comparisons.csv",
    index=False
)

composition.to_csv(
    TABLES / "R14C_Source_Cluster_Composition.csv",
    index=False
)

np.savez_compressed(
    TABLES / "R14C_Bootstrap_Weights.npz",
    weights=weights,
    source_clusters=np.asarray(clusters, dtype=str),
    seed=SEED
)

# ------------------------------------------------------------
# 12. Forest plot of paired threshold effects
# ------------------------------------------------------------

plot_data = effects[
    (effects["comparison"] == "Threshold_Adjustment") &
    (effects["metric"].isin([
        "balanced_accuracy",
        "sensitivity",
        "specificity"
    ]))
].copy()

fig, ax = plt.subplots(figsize=(9, 5.5))

positions = np.arange(len(plot_data))

for i, (_, row) in enumerate(plot_data.iterrows()):

    color = (
        "#2563eb"
        if row["model"] == "Full_SSL"
        else "#e69532"
    )

    estimate = 100 * row["estimate"]
    lower = 100 * row["ci95_lower"]
    upper = 100 * row["ci95_upper"]

    ax.hlines(
        i, lower, upper,
        color=color,
        linewidth=2
    )

    ax.scatter(
        estimate, i,
        color=color,
        s=65,
        zorder=3
    )

ax.axvline(
    0, color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(positions)

ax.set_yticklabels([
    f"{r['model']} — "
    f"{r['metric'].replace('_', ' ').title()}"
    for _, r in plot_data.iterrows()
])

ax.invert_yaxis()

ax.set_xlabel(
    "Adjusted minus frozen threshold "
    "(percentage points)"
)

ax.set_title(
    "Paired threshold adjustment effects\n"
    "95% source-clustered bootstrap confidence intervals"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure_R14C_Clustered_Threshold_Effects.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "Figure_R14C_Clustered_Threshold_Effects.pdf",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 13. Verify immutable inputs
# ------------------------------------------------------------

assert hashlib.sha256(
    PRED_FILE.read_bytes()
).hexdigest() == pred_hash

assert hashlib.sha256(
    THRESHOLD_FILE.read_bytes()
).hexdigest() == threshold_hash

# ------------------------------------------------------------
# 14. Final reproducibility report
# ------------------------------------------------------------

report = {
    "experiment": "R14C",
    "test_videos": 3174,
    "authentic_videos": 72,
    "manipulated_videos": 3102,
    "source_identity_clusters": n_clusters,
    "bootstrap_repetitions": N_BOOT,
    "random_seed": SEED,
    "confidence_level": 0.95,
    "confidence_interval_method": "percentile",
    "resampling_unit": "source_key_metadata",
    "paired_resampling": True,
    "thresholds_fixed_during_bootstrap": True,
    "conditional_on_selected_thresholds": True,
    "multiplicity_adjustment": False,
    "pointwise_confidence_intervals": True,
    "test_threshold_optimization": False,
    "training_performed": False,
    "new_inference_performed": False,
    "threshold_file_sha256": threshold_hash,
    "prediction_file_sha256": pred_hash,
    "runtime_seconds": time.time() - start_time,
    "completed_successfully": True
}

(LOGS / "R14C_Clustered_Bootstrap_Report.json").write_text(
    json.dumps(report, indent=2)
)

# ------------------------------------------------------------
# 15. Display key findings
# ------------------------------------------------------------

display_cols = [
    "model",
    "comparison",
    "metric",
    "estimate",
    "ci95_lower",
    "ci95_upper"
]

print("\n" + "=" * 70)
print("R14C — PAIRED THRESHOLD ADJUSTMENT EFFECTS")
print("=" * 70)

print(
    effects[
        effects["comparison"] == "Threshold_Adjustment"
    ][display_cols]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("REMAINING BALANCED ACCURACY GAP")
print("=" * 70)

print(
    effects[
        (effects["comparison"] == "Remaining_Encoding_Effect") &
        (effects["metric"] == "balanced_accuracy")
    ][display_cols]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("ADJUSTED VERSUS DEFAULT THRESHOLD")
print("=" * 70)

print(
    effects[
        (effects["comparison"] == "Adjusted_vs_Default") &
        (effects["metric"] == "balanced_accuracy")
    ][display_cols]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("FULL_SSL VERSUS NOSSL — ADJUSTED THRESHOLDS")
print("=" * 70)

print(
    model_effects[
        model_effects["condition"] ==
        "C4_Normalized_Adjusted"
    ]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("DIFFERENCE IN THRESHOLD ADJUSTMENT BENEFIT")
print("=" * 70)

print(
    model_effects[
        model_effects["comparison"] ==
        "Difference_in_Adjustment_Benefit"
    ]
    .round(6)
    .to_string(index=False)
)

print(
    "\nRuntime:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nR14C COMPLETED SUCCESSFULLY")
print("Original results preserved.")
print("Paired source-clustered confidence intervals saved.")
print("No threshold optimization performed.")
print("Ready for R15 evidence packaging.")