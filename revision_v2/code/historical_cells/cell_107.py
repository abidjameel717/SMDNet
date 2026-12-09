# ============================================================
# REVISION CELL R4
# Score Distributions, Calibration, Threshold Sensitivity
# and Naturally H.264-Encoded Subset Evaluation
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from pathlib import Path
from scipy.stats import beta
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
TABLES = REVISION / "Tables"
FIGURES = REVISION / "Figures"
LOGS = REVISION / "Logs"

for folder in [TABLES, FIGURES, LOGS]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("R4 — Calibration and Within-Codec Evaluation")
print("=" * 70)

# ------------------------------------------------------------
# 1. Load paired predictions and original metadata
# ------------------------------------------------------------

paired = pd.read_csv(
    PROJECT / "12_Full_Test_Codec_Normalization/"
    "Tables/Cell56_paired_video_predictions.csv"
)

metadata = pd.read_csv(
    PROJECT / "02_Splits/"
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv",
    low_memory=False
)

metadata = metadata[
    metadata["split"].astype(str).str.lower() == "test"
].copy()

metadata = metadata[
    [
        "relative_path",
        "binary_label",
        "source_key_inventory",
        "target1_clean",
        "target2_clean",
        "video_codec",
        "audio_codec",
        "fps",
        "width",
        "height",
        "audio_sample_rate",
        "audio_channels",
        "method"
    ]
]

assert paired["rel"].is_unique
assert metadata["relative_path"].is_unique

df = paired.merge(
    metadata,
    left_on="rel",
    right_on="relative_path",
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(df) == 3174
assert (df["_merge"] == "both").all()
assert (df["label"] == df["binary_label"]).all()
assert df["source_key_inventory"].notna().all()
assert df["video_codec"].notna().all()

df = df.drop(columns="_merge")

y = df["label"].to_numpy(dtype=int)

assert set(np.unique(y)) == {0, 1}
assert (y == 0).sum() == 72
assert (y == 1).sum() == 3102

MODELS = ["Full_SSL", "NoSSL"]
CONDITIONS = ["original", "normalized"]

# Previously reported frozen thresholds.
THRESHOLDS = {
    "Full_SSL": 0.7573,
    "NoSSL": 0.5564
}

for model in MODELS:
    for condition in CONDITIONS:
        p = df[f"{model}_{condition}"].to_numpy()
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

print("\n[1] Data verification")
print("Videos:", len(df))
print("Authentic:", int((y == 0).sum()))
print("Manipulated:", int((y == 1).sum()))
print("Source identities:",
      df["source_key_inventory"].nunique())

print("\nCodec-label distribution:")
print(pd.crosstab(df["video_codec"], df["label"]))

# ------------------------------------------------------------
# 2. Calibration and uncertainty functions
# ------------------------------------------------------------

def reliability_bins(y, p, n_bins=10):

    edges = np.linspace(0, 1, n_bins + 1)

    ids = np.clip(
        np.searchsorted(edges, p, side="right") - 1,
        0,
        n_bins - 1
    )

    rows = []

    for b in range(n_bins):

        mask = ids == b
        n = int(mask.sum())

        if n == 0:
            continue

        mean_score = float(p[mask].mean())
        observed_rate = float(y[mask].mean())

        rows.append({
            "bin": b + 1,
            "lower": edges[b],
            "upper": edges[b + 1],
            "n": n,
            "mean_probability": mean_score,
            "observed_fake_fraction": observed_rate,
            "absolute_gap": abs(mean_score - observed_rate)
        })

    return pd.DataFrame(rows)


def expected_calibration_error(y, p, n_bins=10):

    bins = reliability_bins(y, p, n_bins)

    return float(
        (bins["n"] * bins["absolute_gap"]).sum() / len(y)
    )


def exact_binomial_ci(k, n, alpha=0.05):

    if n == 0:
        return np.nan, np.nan

    lower = (
        0.0 if k == 0
        else beta.ppf(alpha / 2, k, n - k + 1)
    )

    upper = (
        1.0 if k == n
        else beta.ppf(1 - alpha / 2, k + 1, n - k)
    )

    return float(lower), float(upper)


def compute_metrics(y, p, threshold):

    pred = (p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)

    spec_lo, spec_hi = exact_binomial_ci(tn, tn + fp)
    fpr_lo, fpr_hi = exact_binomial_ci(fp, tn + fp)
    sens_lo, sens_hi = exact_binomial_ci(tp, tp + fn)

    return {
        "n": len(y),
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy":
            balanced_accuracy_score(y, pred),
        "macro_f1":
            f1_score(y, pred, average="macro"),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "ece_10bins":
            expected_calibration_error(y, p, 10),
        "ece_20bins":
            expected_calibration_error(y, p, 20),
        "specificity": specificity,
        "specificity_ci95_lower": spec_lo,
        "specificity_ci95_upper": spec_hi,
        "sensitivity": sensitivity,
        "sensitivity_ci95_lower": sens_lo,
        "sensitivity_ci95_upper": sens_hi,
        "fpr": fp / (tn + fp),
        "fpr_ci95_lower": fpr_lo,
        "fpr_ci95_upper": fpr_hi,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

# ------------------------------------------------------------
# 3. Verify original reported results
# ------------------------------------------------------------

expected = {
    ("Full_SSL", "original"): (72, 0, 7, 3095),
    ("Full_SSL", "normalized"): (72, 0, 705, 2397),
    ("NoSSL", "original"): (72, 0, 1, 3101),
    ("NoSSL", "normalized"): (72, 0, 762, 2340)
}

for model in MODELS:
    for condition in CONDITIONS:

        p = df[f"{model}_{condition}"].to_numpy()

        result = compute_metrics(
            y, p, THRESHOLDS[model]
        )

        observed = tuple(
            result[k] for k in ["tn", "fp", "fn", "tp"]
        )

        assert observed == expected[(model, condition)], (
            f"Threshold reproduction mismatch: "
            f"{model}, {condition}, {observed}"
        )

print("\n[2] Original confusion matrices reproduced.")

# ------------------------------------------------------------
# 4. Class-specific score distribution analysis
# ------------------------------------------------------------

score_rows = []
shift_rows = []
calibration_rows = []
bin_rows = []

for model in MODELS:

    for condition in CONDITIONS:

        p = df[f"{model}_{condition}"].to_numpy()

        for label in [0, 1]:

            scores = p[y == label]

            score_rows.append({
                "model": model,
                "encoding": condition,
                "class": (
                    "Authentic" if label == 0
                    else "Manipulated"
                ),
                "n": len(scores),
                "mean": scores.mean(),
                "std": scores.std(ddof=1),
                "median": np.median(scores),
                "q05": np.quantile(scores, 0.05),
                "q25": np.quantile(scores, 0.25),
                "q75": np.quantile(scores, 0.75),
                "q95": np.quantile(scores, 0.95),
                "minimum": scores.min(),
                "maximum": scores.max()
            })

        calibration_rows.append({
            "model": model,
            "encoding": condition,
            **compute_metrics(
                y, p, THRESHOLDS[model]
            ),
            "authentic_class_brier":
                np.mean(p[y == 0] ** 2),
            "manipulated_class_brier":
                np.mean((1 - p[y == 1]) ** 2)
        })

        bins = reliability_bins(y, p, 10)

        bins.insert(0, "encoding", condition)
        bins.insert(0, "model", model)

        bin_rows.append(bins)

    original = df[f"{model}_original"].to_numpy()
    normalized = df[f"{model}_normalized"].to_numpy()

    for label in [0, 1]:

        delta = (normalized - original)[y == label]

        shift_rows.append({
            "model": model,
            "class": (
                "Authentic" if label == 0
                else "Manipulated"
            ),
            "n": len(delta),
            "mean_paired_score_change": delta.mean(),
            "median_paired_score_change": np.median(delta),
            "q25_change": np.quantile(delta, 0.25),
            "q75_change": np.quantile(delta, 0.75),
            "fraction_score_decreased":
                np.mean(delta < 0)
        })

score_table = pd.DataFrame(score_rows)
shift_table = pd.DataFrame(shift_rows)
calibration_table = pd.DataFrame(calibration_rows)
reliability_table = pd.concat(bin_rows, ignore_index=True)

score_table.to_csv(
    TABLES / "R4A_Class_Score_Distributions.csv",
    index=False
)

shift_table.to_csv(
    TABLES / "R4B_Paired_Score_Shifts.csv",
    index=False
)

calibration_table.to_csv(
    TABLES / "R4C_Calibration_and_Performance.csv",
    index=False
)

reliability_table.to_csv(
    TABLES / "R4D_Reliability_Bins.csv",
    index=False
)

print("\n[3] Class-specific prediction scores")
print(
    score_table[
        ["model", "encoding", "class",
         "n", "mean", "median", "std"]
    ].round(6).to_string(index=False)
)

print("\n[4] Paired score changes")
print(shift_table.round(6).to_string(index=False))

print("\n[5] Calibration results")
print(
    calibration_table[
        ["model", "encoding", "brier_score",
         "ece_10bins", "ece_20bins",
         "roc_auc", "balanced_accuracy"]
    ].round(6).to_string(index=False)
)

# ------------------------------------------------------------
# 5. Threshold-sensitivity analysis
# Descriptive test curves only.
# No threshold is selected using test labels.
# ------------------------------------------------------------

threshold_rows = []

for model in MODELS:

    thresholds = np.unique(
        np.r_[
            np.linspace(0, 1, 201),
            THRESHOLDS[model]
        ]
    )

    for condition in CONDITIONS:

        p = df[f"{model}_{condition}"].to_numpy()

        for threshold in thresholds:

            pred = p >= threshold

            sensitivity = pred[y == 1].mean()
            specificity = (~pred[y == 0]).mean()

            threshold_rows.append({
                "model": model,
                "encoding": condition,
                "threshold": threshold,
                "accuracy": np.mean(pred == y),
                "balanced_accuracy":
                    (sensitivity + specificity) / 2,
                "sensitivity": sensitivity,
                "specificity": specificity
            })

threshold_table = pd.DataFrame(threshold_rows)

threshold_table.to_csv(
    TABLES / "R4E_Threshold_Sensitivity.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Naturally H.264-encoded subset
# ------------------------------------------------------------

h264 = df[
    df["video_codec"].str.lower().str.strip() == "h264"
].copy()

yh = h264["label"].to_numpy(dtype=int)

assert len(h264) == 240
assert (yh == 0).sum() == 72
assert (yh == 1).sum() == 168

within_codec_rows = []

for model in MODELS:

    p = h264[f"{model}_original"].to_numpy()

    within_codec_rows.append({
        "model": model,
        "subset": "Naturally_H264",
        **compute_metrics(
            yh, p, THRESHOLDS[model]
        )
    })

# Include the existing visual-only model.
visual = pd.read_csv(
    PROJECT / "05_Predictions/"
    "smdnet_v2_visual_only_test_5window_predictions.csv"
)

visual_subset = h264[["rel", "label"]].merge(
    visual[
        [
            "relative_path",
            "binary_label",
            "visual_only_probability",
            "prediction_frozen"
        ]
    ],
    left_on="rel",
    right_on="relative_path",
    validate="one_to_one"
)

assert len(visual_subset) == 240
assert (
    visual_subset["label"] ==
    visual_subset["binary_label"]
).all()

pv = visual_subset[
    "visual_only_probability"
].to_numpy()

yv = visual_subset["label"].to_numpy()

visual_threshold = 0.9639

visual_result = compute_metrics(
    yv, pv, visual_threshold
)

if np.array_equal(
    (pv >= visual_threshold).astype(int),
    visual_subset["prediction_frozen"].to_numpy()
):
    within_codec_rows.append({
        "model": "Visual_Only",
        "subset": "Naturally_H264",
        **visual_result
    })
else:
    print(
        "Visual_Only threshold requires full-precision "
        "verification; excluded from this table."
    )

within_codec_table = pd.DataFrame(within_codec_rows)

within_codec_table.to_csv(
    TABLES / "R4F_Within_Codec_Evaluation.csv",
    index=False
)

h264.groupby(
    ["label", "category", "method"],
    dropna=False
).size().reset_index(name="n").to_csv(
    TABLES / "R4G_H264_Subset_Composition.csv",
    index=False
)

print("\n[6] Naturally H.264 subset")
print("Total:", len(h264))
print("Authentic:", int((yh == 0).sum()))
print("Manipulated:", int((yh == 1).sum()))

print(
    within_codec_table[
        ["model", "accuracy", "balanced_accuracy",
         "macro_f1", "roc_auc", "specificity",
         "sensitivity", "tn", "fp", "fn", "tp"]
    ].round(6).to_string(index=False)
)

# ------------------------------------------------------------
# 7. Authentic-class uncertainty
# ------------------------------------------------------------

uncertainty_table = calibration_table[
    [
        "model", "encoding", "tn", "fp",
        "specificity",
        "specificity_ci95_lower",
        "specificity_ci95_upper",
        "fpr",
        "fpr_ci95_lower",
        "fpr_ci95_upper"
    ]
].copy()

uncertainty_table.to_csv(
    TABLES / "R4H_Authentic_Class_Exact_CI.csv",
    index=False
)

print("\n[7] Authentic-class uncertainty")
print(
    uncertainty_table.round(6).to_string(index=False)
)

# ------------------------------------------------------------
# 8. Publication-quality figures
# ------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 300
})

COLORS = {
    "original": "#355C9A",
    "normalized": "#D17B35"
}

LABELS = {
    "original": "Original",
    "normalized": "Re-encoded"
}


def save_figure(fig, name):

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# Figure R4A: Class-specific score distributions

fig, axes = plt.subplots(
    2, 2, figsize=(10, 7),
    sharex=True
)

for i, model in enumerate(MODELS):

    for j, label in enumerate([0, 1]):

        ax = axes[i, j]

        for condition in CONDITIONS:

            p = df[f"{model}_{condition}"].to_numpy()
            scores = p[y == label]

            ax.hist(
                scores,
                bins=np.linspace(0, 1, 31),
                weights=np.ones(len(scores)) / len(scores),
                histtype="step",
                linewidth=1.8,
                color=COLORS[condition],
                label=LABELS[condition]
            )

        ax.axvline(
            THRESHOLDS[model],
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Frozen threshold"
        )

        class_name = (
            "Authentic" if label == 0
            else "Manipulated"
        )

        ax.set_title(f"{model} — {class_name}")
        ax.set_xlabel("Manipulation score")
        ax.set_ylabel("Fraction of class")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.15)
        ax.legend()

fig.tight_layout()
save_figure(fig, "Figure_R4A_Score_Distributions")


# Figure R4B: Reliability diagrams

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.5)
)

for ax, model in zip(axes, MODELS):

    ax.plot(
        [0, 1], [0, 1],
        "k--", linewidth=1,
        label="Perfect calibration"
    )

    for condition in CONDITIONS:

        sub = reliability_table[
            (reliability_table["model"] == model) &
            (reliability_table["encoding"] == condition)
        ]

        ax.plot(
            sub["mean_probability"],
            sub["observed_fake_fraction"],
            marker="o",
            linewidth=1.3,
            color=COLORS[condition],
            label=LABELS[condition]
        )

        ax.scatter(
            sub["mean_probability"],
            sub["observed_fake_fraction"],
            s=15 + 180 * sub["n"] / len(df),
            color=COLORS[condition],
            alpha=0.65
        )

    ax.set_title(model)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed manipulated fraction")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    ax.legend()

fig.tight_layout()
save_figure(fig, "Figure_R4B_Reliability_Diagrams")


# Figure R4C: Threshold sensitivity

fig, axes = plt.subplots(
    2, 2, figsize=(10, 7),
    sharex=True
)

for i, model in enumerate(MODELS):

    for j, metric in enumerate(
        ["balanced_accuracy", "accuracy"]
    ):

        ax = axes[i, j]

        for condition in CONDITIONS:

            sub = threshold_table[
                (threshold_table["model"] == model) &
                (threshold_table["encoding"] == condition)
            ]

            ax.plot(
                sub["threshold"],
                sub[metric],
                linewidth=1.8,
                color=COLORS[condition],
                label=LABELS[condition]
            )

        ax.axvline(
            THRESHOLDS[model],
            color="black",
            linestyle="--",
            label="Frozen threshold"
        )

        ax.set_title(
            f"{model} — "
            f"{metric.replace('_', ' ').title()}"
        )

        ax.set_xlabel("Decision threshold")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.2)
        ax.legend()

fig.tight_layout()
save_figure(fig, "Figure_R4C_Threshold_Sensitivity")


# Figure R4D: Class-specific within-codec performance

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(len(within_codec_table))
width = 0.34

for offset, metric, color, label in [
    (-width / 2, "specificity", "#355C9A", "Authentic recall"),
    (width / 2, "sensitivity", "#D17B35", "Manipulated recall")
]:

    values = within_codec_table[metric].to_numpy()

    lower = within_codec_table[
        f"{metric}_ci95_lower"
    ].to_numpy()

    upper = within_codec_table[
        f"{metric}_ci95_upper"
    ].to_numpy()

    errors = np.vstack([
        np.maximum(0, values - lower),
        np.maximum(0, upper - values)
    ])

    ax.bar(
        x + offset,
        values,
        width,
        yerr=errors,
        capsize=4,
        color=color,
        label=label
    )

ax.set_xticks(x)
ax.set_xticklabels(within_codec_table["model"])
ax.set_ylabel("Class-specific recall")
ax.set_ylim(0, 1.08)
ax.set_title("Naturally H.264-encoded test subset")
ax.legend(loc="lower left")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
save_figure(fig, "Figure_R4D_Within_Codec_Performance")

# ------------------------------------------------------------
# 9. Save merged evidence for clustered bootstrap
# ------------------------------------------------------------

df.to_csv(
    REVISION / "Predictions/"
    "R4_Paired_Predictions_With_Metadata.csv",
    index=False
)

summary = {
    "test_videos": len(df),
    "authentic": int((y == 0).sum()),
    "manipulated": int((y == 1).sum()),
    "source_identities":
        int(df["source_key_inventory"].nunique()),
    "h264_subset": len(h264),
    "h264_authentic": int((yh == 0).sum()),
    "h264_manipulated": int((yh == 1).sum()),
    "frozen_thresholds": THRESHOLDS,
    "test_threshold_optimization": False,
    "model_retraining": False,
    "calibration_bins": [10, 20],
    "confidence_interval":
        "Clopper-Pearson, nominal video-level 95%",
    "clustered_uncertainty":
        "Pending next revision cell",
    "independent_validation_recalibration":
        "Not performed in this cell"
}

with open(LOGS / "R4_Analysis_Summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("REVISION CELL R4 COMPLETED")
print("=" * 70)

print("Eight analytical tables generated.")
print("Four figures saved in PNG and PDF formats.")
print("Original results reproduced and preserved.")
print("No test-label threshold optimization performed.")
print("No model retraining performed.")
print("Output directory:", REVISION)