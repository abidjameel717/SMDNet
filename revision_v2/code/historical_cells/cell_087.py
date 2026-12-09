# =============================================================================
# CELL 51 — FROZEN-PREDICTION REPRODUCIBILITY DISCREPANCY AUDIT
# SMD-Net V2 | Scientific Reports
#
# Objectives:
#  1. Match 48 Cell 48 original-video predictions to frozen full-test outputs
#  2. Quantify numerical differences for Full SSL and NoSSL
#  3. Identify largest-discrepancy videos
#  4. Verify classification agreement at frozen thresholds
#  5. Inspect original notebook inference definitions and protocols
#  6. Compare saved Cell 48/49/50 provenance
#  7. Generate diagnostic tables, figures and audit JSON
#
# NO TRAINING | NO GPU REQUIRED | NO VIDEO DECODING | NO DOWNLOAD
# =============================================================================

import ast
import json
import hashlib
import re
import textwrap
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from google.colab import drive

print("=" * 90)
print("CELL 51 — FROZEN PREDICTION REPRODUCIBILITY AUDIT")
print("=" * 90)

# =============================================================================
# 1. MOUNT GOOGLE DRIVE
# =============================================================================

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"
RESULTS = EXP / "Results"

OUT = RESULTS / "Cell51_Reproducibility_Audit"
TABLES = OUT / "Tables"
FIGURES = OUT / "Figures"
REPORTS = OUT / "Reports"

for folder in [OUT, TABLES, FIGURES, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

if not ROOT.is_dir():
    raise FileNotFoundError(
        f"Project directory not found: {ROOT}"
    )

print("Project:", ROOT)

# =============================================================================
# 2. CONFIGURATION
# =============================================================================

THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

TOLERANCES = [
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    5e-3,
    1e-2
]

EXPECTED_VIDEOS = 48

CELL48_PATH = (
    RESULTS /
    "Cell48_Paired_Video_Predictions.csv"
)

CELL48_SIGNATURE = (
    LOGS /
    "Cell48_Run_Signature.json"
)

CELL50_CONSISTENCY = (
    RESULTS /
    "Cell50_Container_Control/Tables/"
    "Table_50A_Inference_Consistency.csv"
)

FROZEN_SPECS = {
    "Full_SSL": {
        "path": (
            ROOT /
            "05_Predictions/"
            "smdnet_v2_final_test_5window_predictions.csv"
        ),
        "probability_column": "probability_manipulated"
    },
    "NoSSL": {
        "path": (
            ROOT /
            "05_Predictions/"
            "smdnet_v2_nossl_test_5window_predictions.csv"
        ),
        "probability_column": "nossl_probability"
    }
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)
    return h.hexdigest()

def normalize_key(value):
    return str(value).replace("\\", "/").lstrip("./")

# =============================================================================
# 3. READ CELL 48 ORIGINAL PREDICTIONS
# =============================================================================

print("\nSTEP 3 — LOADING CELL 48 PREDICTIONS")

if not CELL48_PATH.is_file():
    raise FileNotFoundError(CELL48_PATH)

if not CELL48_SIGNATURE.is_file():
    raise FileNotFoundError(CELL48_SIGNATURE)

cell48 = pd.read_csv(CELL48_PATH)

signature = json.loads(
    CELL48_SIGNATURE.read_text()
)

required_columns = [
    "relative_path",
    "category",
    "binary_label",
    "encoding",
    "Full_SSL_probability",
    "NoSSL_probability"
]

missing = [
    c for c in required_columns
    if c not in cell48.columns
]

if missing:
    raise RuntimeError(
        f"Missing Cell 48 columns: {missing}"
    )

original = cell48[
    cell48["encoding"] == "Original"
].copy()

if len(original) != EXPECTED_VIDEOS:
    raise RuntimeError(
        f"Expected 48 originals, found {len(original)}"
    )

original["join_key"] = original[
    "relative_path"
].map(normalize_key)

if original["join_key"].duplicated().any():
    raise RuntimeError(
        "Duplicate original-video identifiers."
    )

if original["category"].value_counts().to_dict() != {
    "RVRA": 12,
    "RVFA": 12,
    "FVRA": 12,
    "FVFA": 12
}:
    raise RuntimeError(
        "Unexpected category distribution."
    )

expected_labels = (
    original["category"] != "RVRA"
).astype(int)

if not np.array_equal(
    original["binary_label"].astype(int).to_numpy(),
    expected_labels.to_numpy()
):
    raise RuntimeError(
        "Category and binary-label mapping disagree."
    )

print("Original videos:", len(original))
print("Cohort categories:")
print(original["category"].value_counts().to_string())

# =============================================================================
# 4. MATCH FROZEN PREDICTIONS
# =============================================================================

print("\nSTEP 4 — MATCHING FROZEN TEST PREDICTIONS")

matched_tables = []
match_summary = []

for model_name, spec in FROZEN_SPECS.items():

    path = spec["path"]
    probability_column = spec["probability_column"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen prediction archive missing: {path}"
        )

    frozen = pd.read_csv(path)

    for column in [
        "relative_path",
        probability_column
    ]:
        if column not in frozen.columns:
            raise RuntimeError(
                f"{model_name}: missing column {column}. "
                f"Available columns: {list(frozen.columns)}"
            )

    frozen = frozen.copy()

    frozen["join_key"] = frozen[
        "relative_path"
    ].map(normalize_key)

    if frozen["join_key"].duplicated().any():
        raise RuntimeError(
            f"{model_name}: duplicate frozen paths."
        )

    selected = original[
        [
            "join_key",
            "relative_path",
            "category",
            "binary_label",
            f"{model_name}_probability"
        ]
    ].copy()

    selected = selected.rename(
        columns={
            f"{model_name}_probability":
                "cell48_probability"
        }
    )

    frozen_selected = frozen[
        [
            "join_key",
            probability_column
        ]
    ].rename(
        columns={
            probability_column:
                "frozen_probability"
        }
    )

    merged = selected.merge(
        frozen_selected,
        on="join_key",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if not merged["_merge"].eq("both").all():
        missing_keys = merged.loc[
            merged["_merge"] != "both",
            "relative_path"
        ].tolist()

        raise RuntimeError(
            f"{model_name}: unmatched videos: "
            f"{missing_keys[:10]}"
        )

    merged = merged.drop(columns=["_merge"])

    for column in [
        "cell48_probability",
        "frozen_probability"
    ]:
        merged[column] = pd.to_numeric(
            merged[column],
            errors="raise"
        )

    if not np.isfinite(
        merged[
            ["cell48_probability", "frozen_probability"]
        ].to_numpy()
    ).all():
        raise RuntimeError(
            f"{model_name}: non-finite probabilities."
        )

    merged["model"] = model_name

    merged["signed_difference"] = (
        merged["cell48_probability"]
        - merged["frozen_probability"]
    )

    merged["absolute_difference"] = (
        merged["signed_difference"].abs()
    )

    threshold = THRESHOLDS[model_name]

    merged["cell48_prediction"] = (
        merged["cell48_probability"] >= threshold
    ).astype(int)

    merged["frozen_prediction"] = (
        merged["frozen_probability"] >= threshold
    ).astype(int)

    merged["classification_changed"] = (
        merged["cell48_prediction"]
        != merged["frozen_prediction"]
    )

    merged["cell48_correct"] = (
        merged["cell48_prediction"]
        == merged["binary_label"]
    )

    merged["frozen_correct"] = (
        merged["frozen_prediction"]
        == merged["binary_label"]
    )

    merged["frozen_threshold_margin"] = (
        merged["frozen_probability"] - threshold
    ).abs()

    merged["cell48_threshold_margin"] = (
        merged["cell48_probability"] - threshold
    ).abs()

    merged["threshold"] = threshold

    matched_tables.append(merged)

    match_summary.append({
        "model": model_name,
        "frozen_archive": str(path),
        "frozen_archive_sha256": sha256_file(path),
        "frozen_rows": len(frozen),
        "matched_original_videos": len(merged),
        "frozen_probability_column": probability_column
    })

all_differences = pd.concat(
    matched_tables,
    ignore_index=True
)

all_differences.to_csv(
    TABLES /
    "Table_51A_All_Probability_Differences.csv",
    index=False
)

pd.DataFrame(match_summary).to_csv(
    TABLES /
    "Table_51B_Frozen_Archive_Matching.csv",
    index=False
)

print("Frozen matches:", len(all_differences))
print("Models:", all_differences["model"].unique().tolist())

# =============================================================================
# 5. NUMERICAL CONSISTENCY METRICS
# =============================================================================

print("\nSTEP 5 — NUMERICAL CONSISTENCY")

summary_rows = []
tolerance_rows = []

for model_name in THRESHOLDS:

    subset = all_differences[
        all_differences["model"] == model_name
    ].copy()

    abs_diff = subset[
        "absolute_difference"
    ].to_numpy()

    signed_diff = subset[
        "signed_difference"
    ].to_numpy()

    frozen_values = subset[
        "frozen_probability"
    ].to_numpy()

    current_values = subset[
        "cell48_probability"
    ].to_numpy()

    y = subset["binary_label"].astype(int).to_numpy()

    frozen_pred = subset[
        "frozen_prediction"
    ].to_numpy()

    current_pred = subset[
        "cell48_prediction"
    ].to_numpy()

    changed = int(
        subset["classification_changed"].sum()
    )

    summary_rows.append({
        "model": model_name,
        "n": len(subset),
        "mean_signed_difference":
            float(signed_diff.mean()),
        "mean_absolute_difference":
            float(abs_diff.mean()),
        "median_absolute_difference":
            float(np.median(abs_diff)),
        "max_absolute_difference":
            float(abs_diff.max()),
        "rmse_probability_difference":
            float(np.sqrt(np.mean(signed_diff ** 2))),
        "p95_absolute_difference":
            float(np.percentile(abs_diff, 95)),
        "frozen_accuracy":
            float(np.mean(frozen_pred == y)),
        "cell48_accuracy":
            float(np.mean(current_pred == y)),
        "classification_changes": changed,
        "prediction_agreement":
            float(np.mean(frozen_pred == current_pred)),
        "frozen_mean_probability":
            float(frozen_values.mean()),
        "cell48_mean_probability":
            float(current_values.mean()),
        "strict_1e_4_numerical_match":
            bool(np.all(abs_diff <= 1e-4)),
        "frozen_threshold": THRESHOLDS[model_name]
    })

    for tolerance in TOLERANCES:

        tolerance_rows.append({
            "model": model_name,
            "absolute_tolerance": tolerance,
            "within_tolerance": int(
                np.sum(abs_diff <= tolerance)
            ),
            "outside_tolerance": int(
                np.sum(abs_diff > tolerance)
            ),
            "fraction_within_tolerance": float(
                np.mean(abs_diff <= tolerance)
            )
        })

summary = pd.DataFrame(summary_rows)

tolerance_table = pd.DataFrame(
    tolerance_rows
)

summary.to_csv(
    TABLES /
    "Table_51C_Numerical_Consistency_Summary.csv",
    index=False
)

tolerance_table.to_csv(
    TABLES /
    "Table_51D_Tolerance_Sensitivity.csv",
    index=False
)

print("\nNUMERICAL CONSISTENCY SUMMARY")
print(
    summary[
        [
            "model",
            "n",
            "mean_absolute_difference",
            "max_absolute_difference",
            "classification_changes",
            "prediction_agreement",
            "strict_1e_4_numerical_match"
        ]
    ].to_string(index=False)
)

# =============================================================================
# 6. IDENTIFY THE LARGEST DISCREPANCIES
# =============================================================================

print("\nSTEP 6 — LARGEST DISCREPANCIES")

largest = (
    all_differences
    .sort_values(
        ["model", "absolute_difference"],
        ascending=[True, False]
    )
    .groupby("model", group_keys=False)
    .head(12)
    .copy()
)

largest.to_csv(
    TABLES /
    "Table_51E_Top_12_Discrepancies_Per_Model.csv",
    index=False
)

print(
    largest[
        [
            "model",
            "relative_path",
            "category",
            "frozen_probability",
            "cell48_probability",
            "absolute_difference",
            "classification_changed"
        ]
    ].to_string(index=False)
)

# =============================================================================
# 7. CATEGORY-LEVEL DISCREPANCIES
# =============================================================================

print("\nSTEP 7 — CATEGORY-LEVEL ANALYSIS")

category_summary = (
    all_differences
    .groupby(
        ["model", "category"],
        as_index=False
    )
    .agg(
        n=("relative_path", "size"),
        mean_abs_difference=(
            "absolute_difference", "mean"
        ),
        max_abs_difference=(
            "absolute_difference", "max"
        ),
        mean_signed_difference=(
            "signed_difference", "mean"
        ),
        classification_changes=(
            "classification_changed", "sum"
        )
    )
)

category_summary.to_csv(
    TABLES /
    "Table_51F_Category_Discrepancies.csv",
    index=False
)

print(category_summary.to_string(index=False))

# =============================================================================
# 8. VERIFY CELL 50 CONSISTENCY CALCULATIONS
# =============================================================================

print("\nSTEP 8 — CROSS-CHECKING CELL 50")

crosscheck = {
    "cell50_consistency_file_found":
        CELL50_CONSISTENCY.is_file(),
    "cell50_comparison_available": False,
    "max_difference_between_audits": None
}

if CELL50_CONSISTENCY.is_file():

    previous = pd.read_csv(
        CELL50_CONSISTENCY
    )

    required = [
        "model",
        "relative_path",
        "absolute_difference"
    ]

    if all(c in previous.columns for c in required):

        prior = previous[
            required
        ].rename(
            columns={
                "absolute_difference":
                    "cell50_absolute_difference"
            }
        )

        current = all_differences[
            required
        ].rename(
            columns={
                "absolute_difference":
                    "cell51_absolute_difference"
            }
        )

        joined = current.merge(
            prior,
            on=["model", "relative_path"],
            how="outer",
            validate="one_to_one",
            indicator=True
        )

        if not joined["_merge"].eq("both").all():
            raise RuntimeError(
                "Cell 50/51 consistency cohorts differ."
            )

        delta = (
            joined["cell51_absolute_difference"]
            - joined["cell50_absolute_difference"]
        ).abs()

        crosscheck[
            "cell50_comparison_available"
        ] = True

        crosscheck[
            "max_difference_between_audits"
        ] = float(delta.max())

        print(
            "Maximum Cell 50 vs Cell 51 discrepancy:",
            crosscheck[
                "max_difference_between_audits"
            ]
        )

    else:
        print(
            "Cell 50 file has unexpected columns; "
            "cross-check not performed."
        )

else:
    print(
        "Cell 50 consistency CSV not found; "
        "independent Cell 51 analysis remains valid."
    )

# =============================================================================
# 9. NOTEBOOK PROTOCOL INSPECTION
# =============================================================================

print("\nSTEP 9 — INSPECTING ORIGINAL NOTEBOOK PROTOCOL")

notebooks = sorted(
    ROOT.rglob("Video_forgery*.ipynb"),
    key=lambda p: (
        p.name != "Video_forgery (1).ipynb",
        -p.stat().st_size
    )
)

if not notebooks:
    raise FileNotFoundError(
        "Original notebook not found."
    )

NOTEBOOK = notebooks[0]

notebook_hash = sha256_file(NOTEBOOK)

if notebook_hash != signature["notebook_sha256"]:
    raise RuntimeError(
        "Notebook changed since Cell 48."
    )

notebook = json.loads(
    NOTEBOOK.read_text(encoding="utf-8")
)

code_cells = [
    "".join(cell.get("source", []))
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
]

print("Notebook:", NOTEBOOK)
print("Code cells:", len(code_cells))

# Inspect definitions and evaluation protocol without executing them.
# These are static source-code observations, not proof of runtime cause.

KEY_TERMS = [
    "WINDOW_SEC",
    "NUM_FRAMES",
    "decode_visual_segment",
    "decode_audio_segment",
    "get_duration",
    "ffprobe",
    "VideoCapture",
    "CAP_PROP_POS_MSEC",
    "torch.autocast",
    "autocast",
    "float16",
    "bfloat16",
    "sigmoid",
    "threshold",
    "WINDOW_FRACTIONS",
    "linspace",
    "np.linspace",
    "five_window",
    "num_windows"
]

protocol_rows = []

for index, source in enumerate(code_cells):

    try:
        tree = ast.parse(source)
    except SyntaxError:
        continue

    for node in tree.body:

        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue

        name = node.name

        if name not in [
            "get_duration",
            "decode_visual_segment",
            "decode_audio_segment",
            "decode_visual_opencv_exact",
            "decode_visual_ffmpeg_exact_window",
            "SMDNetV2"
        ]:
            continue

        snippet = ast.get_source_segment(
            source, node
        ) or ""

        protocol_rows.append({
            "code_cell_index": index,
            "definition_name": name,
            "source_line": getattr(node, "lineno", None),
            "source_sha256": hashlib.sha256(
                snippet.encode("utf-8")
            ).hexdigest(),
            "source_length": len(snippet),
            "uses_ffmpeg": "ffmpeg" in snippet.lower(),
            "uses_opencv": (
                "cv2" in snippet
                or "VideoCapture" in snippet
            ),
            "uses_torchaudio": "torchaudio" in snippet,
            "uses_seek": (
                "seek" in snippet.lower()
                or "CAP_PROP_POS_MSEC" in snippet
                or "-ss" in snippet
            )
        })

protocol_df = pd.DataFrame(protocol_rows)

protocol_df.to_csv(
    TABLES /
    "Table_51G_Notebook_Decoder_Definition_Inventory.csv",
    index=False
)

# Extract matching protocol lines from relevant original
# evaluation cells. Preserve their original text.

PROTOCOL_CELL_INDICES = [
    33, 39, 40, 44, 49, 51, 54
]

protocol_excerpt = []

for index in PROTOCOL_CELL_INDICES:

    if index >= len(code_cells):
        continue

    source = code_cells[index]

    lines = source.splitlines()

    matches = []

    for line_number, line in enumerate(lines, start=1):

        if any(
            term.lower() in line.lower()
            for term in KEY_TERMS
        ):
            matches.append(
                f"{line_number:04d}: {line[:300]}"
            )

    protocol_excerpt.append(
        f"\n{'=' * 78}\n"
        f"CODE CELL INDEX {index}\n"
        f"{'=' * 78}\n"
        + "\n".join(matches[:250])
    )

PROTOCOL_REPORT = (
    REPORTS /
    "Cell51_Original_Notebook_Protocol_Excerpts.txt"
)

PROTOCOL_REPORT.write_text(
    "\n".join(protocol_excerpt),
    encoding="utf-8"
)

# =============================================================================
# 10. INSPECT WINDOW TIMING AND PRECISION HINTS
# =============================================================================

print("\nSTEP 10 — INFERENCE PROTOCOL DIAGNOSTICS")

def cell_text(index):
    return (
        code_cells[index]
        if index < len(code_cells)
        else ""
    )

source_49 = cell_text(49)
source_40 = cell_text(40)
source_54 = cell_text(54)

diagnostic_rows = []

for label, source in [
    ("Original multimodal implementation", source_49),
    ("Full SSL frozen evaluation", source_40),
    ("NoSSL frozen evaluation", source_54)
]:

    diagnostic_rows.append({
        "source": label,
        "uses_torch_autocast": bool(
            re.search(
                r"(torch\.)?(cuda\.)?amp\.autocast|torch\.autocast",
                source
            )
        ),
        "mentions_float16": "float16" in source,
        "mentions_bfloat16": "bfloat16" in source,
        "mentions_ffprobe": "ffprobe" in source,
        "mentions_get_duration": "get_duration" in source,
        "mentions_cv2_capture": (
            "VideoCapture" in source
        ),
        "mentions_ffmpeg": "ffmpeg" in source.lower(),
        "mentions_five_windows": (
            "5window" in source.lower()
            or "5_window" in source.lower()
            or "five_window" in source.lower()
        ),
        "mentions_window_fractions": (
            "0.25" in source
            and "0.75" in source
        ),
        "mentions_eval_mode": ".eval()" in source,
        "mentions_inference_mode": (
            "inference_mode" in source
        ),
        "source_sha256": hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()
    })

diagnostics = pd.DataFrame(
    diagnostic_rows
)

diagnostics.to_csv(
    TABLES /
    "Table_51H_Inference_Protocol_Diagnostics.csv",
    index=False
)

print(diagnostics.to_string(index=False))

# =============================================================================
# 11. CLASSIFICATION MARGIN ANALYSIS
# =============================================================================

print("\nSTEP 11 — THRESHOLD MARGIN ANALYSIS")

margin_rows = []

for model_name in THRESHOLDS:

    subset = all_differences[
        all_differences["model"] == model_name
    ].copy()

    for margin in [
        0.001,
        0.005,
        0.01,
        0.05,
        0.1
    ]:

        margin_rows.append({
            "model": model_name,
            "margin": margin,
            "frozen_within_margin": int(
                (
                    subset["frozen_threshold_margin"]
                    <= margin
                ).sum()
            ),
            "cell48_within_margin": int(
                (
                    subset["cell48_threshold_margin"]
                    <= margin
                ).sum()
            )
        })

margins = pd.DataFrame(margin_rows)

margins.to_csv(
    TABLES /
    "Table_51I_Threshold_Margin_Sensitivity.csv",
    index=False
)

# =============================================================================
# 12. FIGURES
# =============================================================================

print("\nSTEP 12 — GENERATING DIAGNOSTIC FIGURES")

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 140,
    "savefig.dpi": 300
})

for model_name in THRESHOLDS:

    subset = all_differences[
        all_differences["model"] == model_name
    ].copy()

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    for category in [
        "RVRA", "RVFA", "FVRA", "FVFA"
    ]:

        cat = subset[
            subset["category"] == category
        ]

        ax.scatter(
            cat["frozen_probability"],
            cat["cell48_probability"],
            label=category,
            s=45,
            alpha=0.8
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        linewidth=1
    )

    ax.axhline(
        THRESHOLDS[model_name],
        linestyle=":",
        color="black"
    )

    ax.axvline(
        THRESHOLDS[model_name],
        linestyle=":",
        color="black"
    )

    ax.set_xlabel(
        "Frozen full-test probability"
    )

    ax.set_ylabel(
        "Cell 48 original-video probability"
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=9)

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURES /
            f"Figure_51A_{model_name}_Frozen_Consistency.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

    # Sorted absolute differences
    fig, ax = plt.subplots(figsize=(8, 4.5))

    differences = np.sort(
        subset["absolute_difference"].to_numpy()
    )[::-1]

    ax.plot(
        np.arange(1, len(differences) + 1),
        differences,
        marker="o",
        markersize=3,
        linewidth=1
    )

    ax.axhline(
        1e-4,
        color="black",
        linestyle="--",
        label="Strict tolerance (1e-4)"
    )

    ax.set_xlabel(
        "Video rank (largest difference first)"
    )

    ax.set_ylabel(
        "Absolute probability difference"
    )

    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURES /
            f"Figure_51B_{model_name}_Difference_Ranking.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

# =============================================================================
# 13. AUTOMATED INTERPRETATION
# =============================================================================

print("\nSTEP 13 — PRODUCING REPRODUCIBILITY VERDICT")

verdicts = {}

for _, row in summary.iterrows():

    model = row["model"]

    if row["classification_changes"] > 0:

        verdict = (
            "CLASSIFICATION DISAGREEMENT — investigate "
            "before reporting the robustness analysis."
        )

    elif row["strict_1e_4_numerical_match"]:

        verdict = (
            "NUMERICAL CONSISTENCY PASS at 1e-4, "
            "with identical frozen-threshold decisions."
        )

    else:

        verdict = (
            "CLASSIFICATION CONSISTENCY PASS, but "
            "strict numerical reproduction NOT established."
        )

    verdicts[model] = verdict

    print(model + ":", verdict)

# =============================================================================
# 14. FINAL REPRODUCIBILITY AUDIT
# =============================================================================

audit = {
    "experiment": (
        "Frozen full-test versus Cell 48 original "
        "prediction consistency audit"
    ),
    "dataset": "FakeAVCeleb v1.2",
    "matched_videos_per_model": EXPECTED_VIDEOS,
    "models": list(THRESHOLDS),
    "thresholds": THRESHOLDS,
    "notebook": str(NOTEBOOK),
    "notebook_sha256": notebook_hash,
    "cell48_prediction_sha256": sha256_file(
        CELL48_PATH
    ),
    "frozen_archives": match_summary,
    "numerical_summary": summary.to_dict(
        orient="records"
    ),
    "verdicts": verdicts,
    "cell50_crosscheck": crosscheck,
    "strict_absolute_tolerance": 1e-4,
    "training_performed": False,
    "inference_performed": False,
    "video_decoding_performed": False,
    "dataset_download_performed": False,
    "important_interpretation": (
        "Matching binary decisions is weaker than exact "
        "probability reproduction. Static source inspection "
        "cannot establish the causal origin of numerical differences."
    ),
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

AUDIT_PATH = (
    LOGS /
    "Cell51_Final_Reproducibility_Audit.json"
)

AUDIT_PATH.write_text(
    json.dumps(
        audit,
        indent=2,
        default=str
    )
)

# =============================================================================
# 15. TEXT REPORT
# =============================================================================

report_lines = [
    "SMD-NET V2 — CELL 51 REPRODUCIBILITY AUDIT",
    "=" * 70,
    "",
    f"Notebook: {NOTEBOOK}",
    f"Matched videos per model: {EXPECTED_VIDEOS}",
    "",
    "NUMERICAL CONSISTENCY:",
    summary.to_string(index=False),
    "",
    "CATEGORY DISCREPANCIES:",
    category_summary.to_string(index=False),
    "",
    "VERDICTS:",
]

for model, verdict in verdicts.items():
    report_lines.append(
        f"{model}: {verdict}"
    )

report_lines.extend([
    "",
    "INTERPRETATION:",
    "This is a diagnostic audit of existing saved predictions.",
    "It does not identify the exact cause of numerical drift.",
    "Potential causes require controlled runtime comparisons.",
    "",
    "NO TRAINING OR DATASET DOWNLOAD PERFORMED."
])

REPORT_PATH = (
    REPORTS /
    "Cell51_Reproducibility_Summary.txt"
)

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# =============================================================================
# 16. DISPLAY FINAL OUTPUT
# =============================================================================

print("\n" + "=" * 90)
print("CELL 51 — AUDIT COMPLETED")
print("=" * 90)

print("\nNUMERICAL CONSISTENCY")
print(
    summary[
        [
            "model",
            "mean_absolute_difference",
            "max_absolute_difference",
            "classification_changes",
            "prediction_agreement",
            "strict_1e_4_numerical_match"
        ]
    ].to_string(index=False)
)

print("\nTOLERANCE SENSITIVITY")
print(
    tolerance_table.to_string(index=False)
)

print("\nTHRESHOLD MARGIN SENSITIVITY")
print(
    margins.to_string(index=False)
)

print("\nREPRODUCIBILITY VERDICTS")

for model, verdict in verdicts.items():
    print(f"{model}: {verdict}")

print("\nSAVED OUTPUTS")
print("Tables:", TABLES)
print("Figures:", FIGURES)
print("Notebook protocol excerpts:", PROTOCOL_REPORT)
print("Summary report:", REPORT_PATH)
print("Audit JSON:", AUDIT_PATH)

print("\nTraining: NO")
print("Inference: NO")
print("Dataset download: NO")

print("=" * 90)