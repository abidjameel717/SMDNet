# ============================================================
# REVISION CELL R5
# Source-Identity-Clustered Paired Bootstrap
# ============================================================

import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_auc_score

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
TABLES = REVISION / "Tables"
FIGURES = REVISION / "Figures"
LOGS = REVISION / "Logs"

df = pd.read_csv(
    REVISION / "Predictions/"
    "R4_Paired_Predictions_With_Metadata.csv"
)

SEED = 42
N_BOOT = 2000

rng = np.random.default_rng(SEED)

MODELS = ["Full_SSL", "NoSSL"]

THRESHOLDS = {
    "Full_SSL": 0.7573,
    "NoSSL": 0.5564
}

assert len(df) == 3174
assert df["rel"].is_unique
assert df["source_key_inventory"].notna().all()

y = df["label"].to_numpy(dtype=int)

groups = df["source_key_inventory"].astype(str).to_numpy()

identities, group_index = np.unique(
    groups, return_inverse=True
)

G = len(identities)

assert G == 75

print("=" * 70)
print("R5 — Source-Identity-Clustered Bootstrap")
print("=" * 70)

print("Videos:", len(df))
print("Source identities:", G)
print("Bootstrap replications:", N_BOOT)

print(
    "Authentic source identities:",
    df.loc[df["label"] == 0,
           "source_key_inventory"].nunique()
)

# ------------------------------------------------------------
# 1. Define full-test and naturally H.264 cohorts
# ------------------------------------------------------------

cohorts = {
    "Full_Test": np.ones(len(df), dtype=bool),
    "Naturally_H264":
        df["video_codec"].str.lower().eq("h264").to_numpy()
}

# Shared source-cluster draws preserve paired comparisons.
draws = rng.multinomial(
    G,
    np.full(G, 1 / G),
    size=N_BOOT
)

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "roc_auc",
    "brier_score",
    "mean_fake_score"
]

# ------------------------------------------------------------
# 2. Weighted metric calculation
# ------------------------------------------------------------

def metrics(y, p, threshold, w):

    pred = p >= threshold

    positive = y == 1
    negative = y == 0

    n_pos = w[positive].sum()
    n_neg = w[negative].sum()

    if n_pos == 0 or n_neg == 0:
        return np.full(len(METRICS), np.nan)

    sensitivity = np.sum(
        w[positive] * pred[positive]
    ) / n_pos

    specificity = np.sum(
        w[negative] * (~pred[negative])
    ) / n_neg

    accuracy = np.average(
        pred == y, weights=w
    )

    auc = roc_auc_score(
        y, p, sample_weight=w
    )

    brier = np.average(
        (p - y) ** 2, weights=w
    )

    mean_fake_score = np.average(
        p[positive], weights=w[positive]
    )

    return np.array([
        accuracy,
        (sensitivity + specificity) / 2,
        sensitivity,
        specificity,
        auc,
        brier,
        mean_fake_score
    ])


def interval(values):

    valid = values[np.isfinite(values)]

    if len(valid) == 0:
        return np.nan, np.nan, 0

    lo, hi = np.quantile(valid, [0.025, 0.975])

    return float(lo), float(hi), len(valid)


# ------------------------------------------------------------
# 3. Bootstrap analysis
# ------------------------------------------------------------

point_rows = []
difference_rows = []
model_comparison_rows = []

for cohort_name, mask in cohorts.items():

    print("\nProcessing:", cohort_name)

    yc = y[mask]
    gc = group_index[mask]

    conditions = (
        ["original", "normalized"]
        if cohort_name == "Full_Test"
        else ["original"]
    )

    observed = {}
    bootstrap = {}

    for model in MODELS:

        for condition in conditions:

            key = (model, condition)

            p = df.loc[
                mask, f"{model}_{condition}"
            ].to_numpy()

            threshold = THRESHOLDS[model]

            observed[key] = metrics(
                yc, p, threshold,
                np.ones(len(yc))
            )

            results = np.empty(
                (N_BOOT, len(METRICS))
            )

            for b in range(N_BOOT):

                weights = draws[b, gc]

                results[b] = metrics(
                    yc, p, threshold, weights
                )

            bootstrap[key] = results

            for j, metric in enumerate(METRICS):

                lo, hi, valid = interval(
                    results[:, j]
                )

                point_rows.append({
                    "cohort": cohort_name,
                    "model": model,
                    "encoding": condition,
                    "metric": metric,
                    "estimate": observed[key][j],
                    "ci95_lower": lo,
                    "ci95_upper": hi,
                    "valid_replications": valid,
                    "degenerate_interval":
                        bool(np.isfinite(lo) and lo == hi)
                })

            print("Completed:", model, condition)

    # --------------------------------------------------------
    # 4. Paired encoding effects
    # --------------------------------------------------------

    if cohort_name == "Full_Test":

        for model in MODELS:

            original = (model, "original")
            normalized = (model, "normalized")

            delta_point = (
                observed[normalized] -
                observed[original]
            )

            delta_boot = (
                bootstrap[normalized] -
                bootstrap[original]
            )

            for j, metric in enumerate(METRICS):

                lo, hi, valid = interval(
                    delta_boot[:, j]
                )

                difference_rows.append({
                    "cohort": cohort_name,
                    "model": model,
                    "comparison": "normalized_minus_original",
                    "metric": metric,
                    "difference": delta_point[j],
                    "ci95_lower": lo,
                    "ci95_upper": hi,
                    "valid_replications": valid
                })

        # Difference in re-encoding effects between models.
        full_effect = (
            bootstrap[("Full_SSL", "normalized")] -
            bootstrap[("Full_SSL", "original")]
        )

        nossl_effect = (
            bootstrap[("NoSSL", "normalized")] -
            bootstrap[("NoSSL", "original")]
        )

        interaction = full_effect - nossl_effect

        interaction_point = (
            observed[("Full_SSL", "normalized")] -
            observed[("Full_SSL", "original")] -
            observed[("NoSSL", "normalized")] +
            observed[("NoSSL", "original")]
        )

        for j, metric in enumerate(METRICS):

            lo, hi, valid = interval(
                interaction[:, j]
            )

            model_comparison_rows.append({
                "cohort": cohort_name,
                "encoding": "paired_encoding_effect",
                "comparison":
                    "Full_SSL_effect_minus_NoSSL_effect",
                "metric": metric,
                "difference": interaction_point[j],
                "ci95_lower": lo,
                "ci95_upper": hi,
                "valid_replications": valid
            })

    # --------------------------------------------------------
    # 5. Paired model comparisons
    # --------------------------------------------------------

    for condition in conditions:

        full = ("Full_SSL", condition)
        nossl = ("NoSSL", condition)

        delta_point = observed[full] - observed[nossl]

        delta_boot = (
            bootstrap[full] -
            bootstrap[nossl]
        )

        for j, metric in enumerate(METRICS):

            lo, hi, valid = interval(
                delta_boot[:, j]
            )

            model_comparison_rows.append({
                "cohort": cohort_name,
                "encoding": condition,
                "comparison": "Full_SSL_minus_NoSSL",
                "metric": metric,
                "difference": delta_point[j],
                "ci95_lower": lo,
                "ci95_upper": hi,
                "valid_replications": valid
            })

# ------------------------------------------------------------
# 6. Save results
# ------------------------------------------------------------

point_table = pd.DataFrame(point_rows)
difference_table = pd.DataFrame(difference_rows)
comparison_table = pd.DataFrame(model_comparison_rows)

point_table.to_csv(
    TABLES / "R5A_Clustered_Metric_Confidence_Intervals.csv",
    index=False
)

difference_table.to_csv(
    TABLES / "R5B_Clustered_Paired_Encoding_Effects.csv",
    index=False
)

comparison_table.to_csv(
    TABLES / "R5C_Clustered_Paired_Model_Comparisons.csv",
    index=False
)

cluster_table = df.groupby(
    ["source_key_inventory", "label"]
).size().unstack(fill_value=0)

cluster_table.to_csv(
    TABLES / "R5D_Source_Cluster_Composition.csv"
)

print("\n[1] Clustered confidence intervals")

print(
    point_table[
        point_table["metric"].isin([
            "balanced_accuracy",
            "roc_auc",
            "sensitivity"
        ])
    ].round(6).to_string(index=False)
)

print("\n[2] Paired encoding effects")

print(
    difference_table.round(6).to_string(index=False)
)

print("\n[3] Paired model comparisons")

print(
    comparison_table[
        comparison_table["metric"].isin([
            "balanced_accuracy",
            "roc_auc",
            "brier_score",
            "mean_fake_score"
        ])
    ].round(6).to_string(index=False)
)

# ------------------------------------------------------------
# 7. Forest plot of paired encoding effects
# ------------------------------------------------------------

plot_metrics = [
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "roc_auc"
]

plot_df = difference_table[
    difference_table["metric"].isin(plot_metrics)
].copy()

plot_df["label"] = (
    plot_df["model"] + " — " +
    plot_df["metric"].str.replace("_", " ").str.title()
)

fig, ax = plt.subplots(figsize=(9, 5.5))

for i, (_, row) in enumerate(plot_df.iterrows()):

    estimate = row["difference"] * 100
    lo = row["ci95_lower"] * 100
    hi = row["ci95_upper"] * 100

    color = (
        "#355C9A" if row["model"] == "Full_SSL"
        else "#D17B35"
    )

    ax.hlines(i, lo, hi, color=color, linewidth=1.8)
    ax.plot(estimate, i, "o", color=color, markersize=6)

ax.axvline(0, color="black", linestyle="--")

ax.set_yticks(np.arange(len(plot_df)))
ax.set_yticklabels(plot_df["label"])
ax.invert_yaxis()

ax.set_xlabel(
    "Re-encoded minus original (percentage points)"
)

ax.set_title(
    "Paired re-encoding effects with source-clustered 95% CIs"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "Figure_R5_Clustered_Encoding_Effects.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    FIGURES / "Figure_R5_Clustered_Encoding_Effects.pdf",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ------------------------------------------------------------
# 8. Save reproducibility information
# ------------------------------------------------------------

summary = {
    "seed": SEED,
    "bootstrap_replications": N_BOOT,
    "source_identity_clusters": G,
    "resampling_unit": "source_key_inventory",
    "paired_resampling": True,
    "interval_type": "percentile_95",
    "test_threshold_optimization": False,
    "model_retraining": False,
    "multiplicity_adjustment": False,
    "interpretation": "Exploratory pointwise intervals",
    "limitations": [
        "Source clustering does not fully account for "
        "shared target identities.",
        "Perfect observed specificity may yield a "
        "degenerate bootstrap interval.",
        "Intervals do not capture training-seed variability.",
        "Naturally H264 subset is not a randomized codec intervention."
    ]
}

with open(LOGS / "R5_Bootstrap_Summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("REVISION CELL R5 COMPLETED")
print("=" * 70)

print("Four statistical tables generated.")
print("Forest plot saved.")
print("No model retraining performed.")
print("Original experimental files preserved.")