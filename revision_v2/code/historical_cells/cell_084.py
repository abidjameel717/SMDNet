# =============================================================================
# CELL 48 — CORRECTED COMPLETE PAIRED ROBUSTNESS EVALUATION
# SMD-Net V2 | Scientific Reports
#
# FIX: Loads matching architecture + decoder definitions from the SAME
# original notebook implementation, avoiding the VisualEncoder conflict.
#
# Includes:
#   Google Drive mounting
#   Original notebook discovery
#   Original model / decoder recovery
#   Strict Full SSL and NoSSL checkpoint loading
#   Five-window inference on 48 original + 48 normalized videos
#   Resumable video-level prediction storage
#   Performance tables, paired tests, confidence intervals, figures
#
# NO RETRAINING | NO FULL DATASET DOWNLOAD
# =============================================================================

import os
import sys
import ast
import json
import time
import shutil
import hashlib
import subprocess
import warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import torchaudio
import matplotlib.pyplot as plt

from torchvision.models import resnet18, ResNet18_Weights
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from google.colab import drive

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. MOUNT DRIVE AND CONFIGURE GPU
# =============================================================================

print("=" * 90)
print("CELL 48 — CORRECTED SMD-NET V2 PAIRED INFERENCE")
print("=" * 90)

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

if not ROOT.is_dir():
    raise FileNotFoundError(
        f"Project folder unavailable: {ROOT}"
    )

if not torch.cuda.is_available():
    raise RuntimeError(
        "Enable a T4 GPU in Runtime > Change runtime type."
    )

DEVICE = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("Project:", ROOT)

EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"
RESULTS = EXP / "Results"
TABLES = RESULTS / "Tables"
FIGURES = RESULTS / "Figures"

for folder in [LOGS, RESULTS, TABLES, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = LOGS / "Cell45_Processing_Manifest.csv"

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(
        "Cell 45 processing manifest is missing."
    )

manifest = pd.read_csv(MANIFEST_PATH)

if len(manifest) != 48:
    raise ValueError(
        f"Expected 48 selected videos; found {len(manifest)}."
    )

if not manifest["relative_path"].is_unique:
    raise ValueError("Duplicate relative paths in manifest.")

if not manifest["status"].eq("complete").all():
    raise ValueError("Cell 45 contains incomplete videos.")

expected_categories = {
    "RVRA": 12,
    "RVFA": 12,
    "FVRA": 12,
    "FVFA": 12
}

if manifest["category"].value_counts().to_dict() != expected_categories:
    raise ValueError("Unexpected category distribution.")

# =============================================================================
# 2. FIND THE ORIGINAL NOTEBOOK
# =============================================================================

print("\nSTEP 2 — LOCATING ORIGINAL NOTEBOOK")

notebooks = list(
    ROOT.rglob("Video_forgery*.ipynb")
)

if not notebooks:
    raise FileNotFoundError(
        "Upload Video_forgery (1).ipynb to the project folder."
    )

notebooks.sort(
    key=lambda p: (
        p.name != "Video_forgery (1).ipynb",
        -p.stat().st_size
    )
)

NOTEBOOK = notebooks[0]

print("Notebook:", NOTEBOOK)

notebook_bytes = NOTEBOOK.read_bytes()

NOTEBOOK_SHA256 = hashlib.sha256(
    notebook_bytes
).hexdigest()

notebook = json.loads(
    notebook_bytes.decode("utf-8")
)

code_cells = [
    "".join(cell.get("source", []))
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
]

print("Code cells:", len(code_cells))
print("Notebook SHA-256:", NOTEBOOK_SHA256)

# =============================================================================
# 3. RECOVER CONSISTENT ORIGINAL MODEL DEFINITIONS
# =============================================================================

print("\nSTEP 3 — RECOVERING MATCHING MODEL DEFINITIONS")

MODEL_NAMES = [
    "VisualEncoder",
    "AudioEncoder",
    "ProjectionHead",
    "FusionClassifier",
    "SMDNetV2"
]

DECODER_NAMES = [
    "preprocess_rgb_frame",
    "decode_visual_opencv_exact",
    "decode_visual_ffmpeg_exact_window",
    "decode_visual_segment",
    "decode_audio_segment"
]

REQUIRED_NAMES = MODEL_NAMES + DECODER_NAMES

# Find the last notebook code cell that defines the complete
# original multimodal model and all its decoders together.
#
# This prevents accidentally selecting a later Visual-Only
# implementation with a different constructor.

compatible_cells = []

for index, source in enumerate(code_cells):

    try:
        tree = ast.parse(source)
    except SyntaxError:
        continue

    definitions = {
        node.name: node
        for node in tree.body
        if isinstance(
            node,
            (ast.FunctionDef, ast.ClassDef)
        )
    }

    if all(name in definitions for name in REQUIRED_NAMES):
        compatible_cells.append(
            (index, source, definitions)
        )

if not compatible_cells:
    raise RuntimeError(
        "No single notebook code cell contains the complete "
        "matching multimodal model and decoder implementation."
    )

# Prefer the most recent complete multimodal implementation.
SOURCE_INDEX, SOURCE, DEFINITIONS = compatible_cells[-1]

print("Selected original code-cell index:", SOURCE_INDEX)
print("Available complete implementations:",
      [x[0] for x in compatible_cells])

# The supplied original notebook has this implementation at
# zero-based code-cell index 49. Fail rather than silently
# accepting an unexpected notebook revision.
if SOURCE_INDEX != 49:
    raise RuntimeError(
        "Unexpected original implementation index "
        f"{SOURCE_INDEX} (expected 49). "
        "Verify that this is the same original notebook."
    )

# Compile ONLY the original class/function definitions.
# Do not execute training, downloads, or notebook top-level code.
#
# Execute only your own trusted notebook.

for name in REQUIRED_NAMES:

    node = DEFINITIONS[name]

    isolated_module = ast.Module(
        body=[node],
        type_ignores=[]
    )

    ast.fix_missing_locations(isolated_module)

    compiled = compile(
        isolated_module,
        f"{NOTEBOOK.name}:code_cell_{SOURCE_INDEX}:{name}",
        "exec"
    )

    exec(compiled, globals())

print("Original model classes: recovered")
print("Original audiovisual decoders: recovered")

# =============================================================================
# 4. ORIGINAL INFERENCE CONSTANTS
# =============================================================================

print("\nSTEP 4 — CONFIGURING ORIGINAL INFERENCE PROTOCOL")

WINDOW_SEC = 0.8
NUM_FRAMES = 16

AUDIO_SR = 16000
AUDIO_SAMPLES = 12800

N_FFT = 640
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128

IMAGE_SIZE = 224
RESIZE_SHORT = 256

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=AUDIO_SR,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    f_min=0.0,
    f_max=8000.0,
    power=2.0,
    center=True
)

ffmpeg_path = shutil.which("ffmpeg")

if ffmpeg_path is None:
    raise RuntimeError("FFmpeg is unavailable.")

DECODER_STATS = {
    "opencv_success": 0,
    "ffmpeg_fallback": 0,
    "complete_failure": 0
}

WINDOW_FRACTIONS = np.array(
    [0.0, 0.25, 0.5, 0.75, 1.0],
    dtype=np.float64
)

THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

print("Window duration:", WINDOW_SEC)
print("Frames per window:", NUM_FRAMES)
print("Audio sampling rate:", AUDIO_SR)
print("Windows per video:", len(WINDOW_FRACTIONS))
print("Thresholds:", THRESHOLDS)

# =============================================================================
# 5. LOAD ORIGINAL TRAINED CHECKPOINTS
# =============================================================================

print("\nSTEP 5 — LOADING ORIGINAL BEST CHECKPOINTS")

CHECKPOINTS = {
    "Full_SSL": (
        ROOT /
        "04_Checkpoints/Full_SSL_Initialized_Fast/"
        "smdnet_v2_full_best.pt"
    ),
    "NoSSL": (
        ROOT /
        "04_Checkpoints/NoSSL_Fast/"
        "smdnet_v2_nossl_best.pt"
    )
}

models = {}
checkpoint_metadata = {}

for name, checkpoint_path in CHECKPOINTS.items():

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"Model state dictionary missing: {name}"
        )

    if checkpoint.get("test_data_used") is not False:
        raise RuntimeError(
            f"Checkpoint provenance check failed: {name}"
        )

    if (
        name == "NoSSL"
        and checkpoint.get("stageA_loaded") is not False
    ):
        raise RuntimeError(
            "NoSSL checkpoint has unexpected SSL initialization."
        )

    model = SMDNetV2(
        pretrained_visual=False
    )

    # Strict loading verifies every parameter/buffer name
    # and shape against the original architecture.
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    models[name] = model

    checkpoint_metadata[name] = {
        "path": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "architecture_sha256": checkpoint.get(
            "architecture_sha256"
        ),
        "test_data_used": checkpoint.get(
            "test_data_used"
        ),
        "sampler_protocol": str(
            checkpoint.get("sampler_protocol")
        ),
        "decoder_protocol": str(
            checkpoint.get("decoder_protocol")
        )
    }

    print(
        name,
        "| strict loading: PASS",
        "| epoch:",
        checkpoint.get("epoch")
    )

architecture_hashes = {
    checkpoint_metadata[name]["architecture_sha256"]
    for name in checkpoint_metadata
}

if len(architecture_hashes) != 1 or None in architecture_hashes:
    raise RuntimeError(
        "Full SSL and NoSSL architecture fingerprints differ."
    )

print("\nBoth multimodal checkpoints loaded successfully.")

# =============================================================================
# 6. VERIFY MEDIA FILES
# =============================================================================

print("\nSTEP 6 — VERIFYING PAIRED VIDEO FILES")

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()

for _, row in manifest.iterrows():

    original = Path(str(row["original_path"]))
    normalized = Path(str(row["normalized_path"]))

    if not original.is_file():
        raise FileNotFoundError(original)

    if not normalized.is_file():
        raise FileNotFoundError(normalized)

    if sha256_file(original).lower() != str(
        row["expected_sha256"]
    ).lower():
        raise RuntimeError(
            f"Original checksum mismatch: {original}"
        )

print("All 48 original files verified.")
print("All 48 normalized files found.")

# =============================================================================
# 7. VIDEO DURATION AND FIVE-WINDOW STARTS
# =============================================================================

def probe_duration(path):

    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    duration = float(
        result.stdout.strip()
    )

    if not np.isfinite(duration) or duration <= 0:
        raise RuntimeError(
            f"Invalid video duration: {path}"
        )

    return duration

def five_window_starts(original_path):

    duration = probe_duration(original_path)

    max_start = max(
        0.0,
        duration - WINDOW_SEC
    )

    return (
        WINDOW_FRACTIONS * max_start
    ), duration

# =============================================================================
# 8. RESUMABLE OUTPUT FILES
# =============================================================================

PREDICTION_FILE = (
    RESULTS /
    "Cell48_Paired_Video_Predictions.csv"
)

WINDOW_FILE = (
    RESULTS /
    "Cell48_Paired_Window_Predictions.csv"
)

RUN_SIGNATURE_FILE = (
    LOGS /
    "Cell48_Run_Signature.json"
)

signature = {
    "notebook_sha256": NOTEBOOK_SHA256,
    "source_code_cell_index": SOURCE_INDEX,
    "checkpoint_paths": {
        name: str(path)
        for name, path in CHECKPOINTS.items()
    },
    "checkpoint_sha256": {
        name: sha256_file(path)
        for name, path in CHECKPOINTS.items()
    },
    "thresholds": THRESHOLDS,
    "window_seconds": WINDOW_SEC,
    "window_fractions": WINDOW_FRACTIONS.tolist(),
    "manifest_sha256": sha256_file(MANIFEST_PATH),
    "decoder_protocol": "original_notebook_code_cell_49"
}

if RUN_SIGNATURE_FILE.is_file():

    previous_signature = json.loads(
        RUN_SIGNATURE_FILE.read_text()
    )

    if previous_signature != signature:
        raise RuntimeError(
            "Existing Cell 48 results were generated using "
            "a different notebook, checkpoint, manifest, "
            "or inference protocol. Do not mix runs. "
            "Archive the previous Cell48 output files "
            "before starting a new experiment."
        )

else:

    if PREDICTION_FILE.exists() or WINDOW_FILE.exists():
        raise RuntimeError(
            "Previous prediction files exist without a "
            "run signature. Archive those files before "
            "running this corrected evaluation."
        )

    RUN_SIGNATURE_FILE.write_text(
        json.dumps(signature, indent=2)
    )

if PREDICTION_FILE.is_file():

    predictions = pd.read_csv(
        PREDICTION_FILE
    ).to_dict("records")

else:
    predictions = []

if WINDOW_FILE.is_file():

    window_predictions = pd.read_csv(
        WINDOW_FILE
    ).to_dict("records")

else:
    window_predictions = []

done = {
    (
        str(record["relative_path"]),
        str(record["encoding"])
    )
    for record in predictions
}

def save_progress():

    # Atomic local writes followed by Drive replacement.
    # This avoids replacing a valid CSV with a partial CSV.

    for records, destination in [
        (predictions, PREDICTION_FILE),
        (window_predictions, WINDOW_FILE)
    ]:

        temporary = Path("/content") / (
            destination.stem + ".tmp.csv"
        )

        pd.DataFrame(records).to_csv(
            temporary,
            index=False
        )

        shutil.copy2(
            temporary,
            destination
        )

# =============================================================================
# 9. ORIGINAL MODEL INFERENCE
# =============================================================================

def infer_one_video(video_path, starts):

    model_scores = {
        "Full_SSL": [],
        "NoSSL": []
    }

    window_records = []

    with torch.inference_mode():

        for window_id, start in enumerate(starts):

            visual = decode_visual_segment(
                video_path,
                float(start)
            )

            audio = decode_audio_segment(
                video_path,
                float(start)
            )

            if not isinstance(visual, torch.Tensor):
                raise TypeError(
                    "Original visual decoder returned a non-tensor."
                )

            if not isinstance(audio, torch.Tensor):
                raise TypeError(
                    "Original audio decoder returned a non-tensor."
                )

            visual = (
                visual.unsqueeze(0)
                .to(DEVICE)
            )

            audio = (
                audio.unsqueeze(0)
                .to(DEVICE)
            )

            for model_name, model in models.items():

                # Full float32 inference for a clear,
                # reproducible baseline without AMP differences.
                output = model(
                    visual,
                    audio
                )

                logit = output["logit"]

                probability = float(
                    torch.sigmoid(
                        logit
                    ).detach().cpu().reshape(-1)[0]
                )

                if not np.isfinite(probability):
                    raise RuntimeError(
                        f"Non-finite prediction: {model_name}"
                    )

                model_scores[
                    model_name
                ].append(probability)

                window_records.append({
                    "model": model_name,
                    "window_id": int(window_id),
                    "start_sec": float(start),
                    "window_fraction": float(
                        WINDOW_FRACTIONS[window_id]
                    ),
                    "probability": probability
                })

            del visual, audio

    return model_scores, window_records

# =============================================================================
# 10. RUN ALL 48 PAIRED VIDEOS
# =============================================================================

print("\nSTEP 7 — STARTING PAIRED INFERENCE")

start_time = time.time()

for index, row in manifest.iterrows():

    relative_path = str(
        row["relative_path"]
    )

    category = str(
        row["category"]
    )

    original = Path(
        str(row["original_path"])
    )

    normalized = Path(
        str(row["normalized_path"])
    )

    starts, duration = five_window_starts(
        original
    )

    for encoding, path in [
        ("Original", original),
        ("Normalized", normalized)
    ]:

        identifier = (
            relative_path,
            encoding
        )

        if identifier in done:

            print(
                f"[{index+1:02d}/48] "
                f"{encoding}: already completed"
            )

            continue

        scores, windows = infer_one_video(
            path,
            starts
        )

        record = {
            "relative_path": relative_path,
            "category": category,
            "binary_label": (
                0 if category == "RVRA" else 1
            ),
            "encoding": encoding,
            "original_duration_sec": duration
        }

        for model_name in models:

            probability = float(
                np.mean(
                    scores[model_name]
                )
            )

            record[
                f"{model_name}_probability"
            ] = probability

            record[
                f"{model_name}_prediction_frozen"
            ] = int(
                probability >= THRESHOLDS[model_name]
            )

            record[
                f"{model_name}_prediction_05"
            ] = int(
                probability >= 0.5
            )

        new_windows = [
            {
                "relative_path": relative_path,
                "category": category,
                "encoding": encoding,
                **window
            }
            for window in windows
        ]

        # Store video and window results together.
        predictions.append(record)
        window_predictions.extend(new_windows)

        save_progress()

        done.add(identifier)

        print(
            f"[{index+1:02d}/48] "
            f"{encoding:10s} | "
            f"Full SSL={record['Full_SSL_probability']:.6f} | "
            f"NoSSL={record['NoSSL_probability']:.6f}",
            flush=True
        )

    torch.cuda.empty_cache()

elapsed_minutes = (
    time.time() - start_time
) / 60

print(
    "\nInference processing time (minutes):",
    round(elapsed_minutes, 2)
)

# =============================================================================
# 11. VERIFY COMPLETE PREDICTION DATA
# =============================================================================

print("\nSTEP 8 — VERIFYING ALL PREDICTIONS")

pred = pd.read_csv(
    PREDICTION_FILE
)

window_df = pd.read_csv(
    WINDOW_FILE
)

if len(pred) != 96:
    raise RuntimeError(
        f"Expected 96 video predictions, got {len(pred)}."
    )

if len(window_df) != 960:
    raise RuntimeError(
        f"Expected 960 window predictions, got {len(window_df)}."
    )

if pred.duplicated(
    ["relative_path", "encoding"]
).any():
    raise RuntimeError(
        "Duplicate video predictions found."
    )

if not pred.groupby(
    "relative_path"
)["encoding"].nunique().eq(2).all():
    raise RuntimeError(
        "Incomplete original/normalized pairs."
    )

print("Video-level predictions:", len(pred))
print("Window-level predictions:", len(window_df))
print("Paired inference: COMPLETE")

# =============================================================================
# 12. PERFORMANCE TABLE
# =============================================================================

print("\nSTEP 9 — GENERATING PERFORMANCE TABLES")

metric_rows = []

for model_name in models:

    for encoding in [
        "Original",
        "Normalized"
    ]:

        subset = pred[
            pred["encoding"] == encoding
        ]

        y = subset[
            "binary_label"
        ].astype(int).to_numpy()

        probabilities = subset[
            f"{model_name}_probability"
        ].to_numpy()

        for threshold_label, threshold in [
            ("Frozen", THRESHOLDS[model_name]),
            ("Default_0.5", 0.5)
        ]:

            predicted = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y,
                predicted,
                labels=[0, 1]
            ).ravel()

            metric_rows.append({
                "model": model_name,
                "encoding": encoding,
                "threshold_type": threshold_label,
                "threshold": threshold,
                "n": len(y),
                "accuracy": accuracy_score(
                    y, predicted
                ),
                "balanced_accuracy":
                    balanced_accuracy_score(
                        y, predicted
                    ),
                "macro_f1": f1_score(
                    y,
                    predicted,
                    average="macro",
                    zero_division=0
                ),
                "precision_fake": precision_score(
                    y,
                    predicted,
                    zero_division=0
                ),
                "recall_fake": recall_score(
                    y,
                    predicted,
                    zero_division=0
                ),
                "roc_auc": roc_auc_score(
                    y,
                    probabilities
                ),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp)
            })

metrics = pd.DataFrame(
    metric_rows
)

metrics.to_csv(
    TABLES /
    "Table_48A_Encoding_Robustness_Performance.csv",
    index=False
)

# =============================================================================
# 13. PAIRED PREDICTION STABILITY
# =============================================================================

print("\nSTEP 10 — PAIRED PREDICTION STABILITY")

paired_tables = {}
stability_rows = []

for model_name in models:

    wide = pred.pivot(
        index="relative_path",
        columns="encoding",
        values=f"{model_name}_probability"
    )

    labels = (
        pred.drop_duplicates("relative_path")
        .set_index("relative_path")[
            ["category", "binary_label"]
        ]
    )

    wide = wide.join(
        labels
    )

    wide["probability_difference"] = (
        wide["Normalized"]
        - wide["Original"]
    )

    wide["original_prediction"] = (
        wide["Original"]
        >= THRESHOLDS[model_name]
    ).astype(int)

    wide["normalized_prediction"] = (
        wide["Normalized"]
        >= THRESHOLDS[model_name]
    ).astype(int)

    wide["prediction_changed"] = (
        wide["original_prediction"]
        != wide["normalized_prediction"]
    )

    paired_tables[model_name] = wide

    stability_rows.append({
        "model": model_name,
        "n_pairs": len(wide),
        "mean_probability_change": float(
            wide["probability_difference"].mean()
        ),
        "mean_absolute_probability_change": float(
            wide["probability_difference"].abs().mean()
        ),
        "median_absolute_probability_change": float(
            wide["probability_difference"].abs().median()
        ),
        "prediction_flips": int(
            wide["prediction_changed"].sum()
        ),
        "prediction_flip_rate": float(
            wide["prediction_changed"].mean()
        )
    })

    wide.reset_index().to_csv(
        TABLES /
        f"Table_48B_{model_name}_Paired_Changes.csv",
        index=False
    )

stability = pd.DataFrame(
    stability_rows
)

stability.to_csv(
    TABLES /
    "Table_48C_Paired_Prediction_Stability.csv",
    index=False
)

# =============================================================================
# 14. PAIRED BOOTSTRAP + EXACT MCNEMAR
# =============================================================================

print("\nSTEP 11 — STATISTICAL VALIDATION")

rng = np.random.default_rng(
    20261010
)

statistical_rows = []

for model_name, wide in paired_tables.items():

    y = wide[
        "binary_label"
    ].astype(int).to_numpy()

    original_predictions = wide[
        "original_prediction"
    ].to_numpy()

    normalized_predictions = wide[
        "normalized_prediction"
    ].to_numpy()

    original_correct = (
        original_predictions == y
    ).astype(int)

    normalized_correct = (
        normalized_predictions == y
    ).astype(int)

    observed_difference = float(
        normalized_correct.mean()
        - original_correct.mean()
    )

    bootstrap_differences = []

    for _ in range(5000):

        indices = rng.integers(
            0,
            len(y),
            len(y)
        )

        difference = (
            normalized_correct[indices].mean()
            - original_correct[indices].mean()
        )

        bootstrap_differences.append(
            difference
        )

    ci_low, ci_high = np.quantile(
        bootstrap_differences,
        [0.025, 0.975]
    )

    original_correct_normalized_wrong = int(
        (
            (original_correct == 1)
            & (normalized_correct == 0)
        ).sum()
    )

    original_wrong_normalized_correct = int(
        (
            (original_correct == 0)
            & (normalized_correct == 1)
        ).sum()
    )

    discordant = (
        original_correct_normalized_wrong
        + original_wrong_normalized_correct
    )

    if discordant > 0:

        p_value = float(
            binomtest(
                min(
                    original_correct_normalized_wrong,
                    original_wrong_normalized_correct
                ),
                n=discordant,
                p=0.5
            ).pvalue
        )

    else:
        p_value = 1.0

    statistical_rows.append({
        "model": model_name,
        "n_pairs": len(y),
        "accuracy_difference_normalized_minus_original":
            observed_difference,
        "bootstrap_95ci_lower": float(ci_low),
        "bootstrap_95ci_upper": float(ci_high),
        "original_correct_normalized_wrong":
            original_correct_normalized_wrong,
        "original_wrong_normalized_correct":
            original_wrong_normalized_correct,
        "exact_mcnemar_p": p_value,
        "bootstrap_resamples": 5000
    })

stats = pd.DataFrame(
    statistical_rows
)

# Holm adjustment for the two model-level tests.
pvalues = stats[
    "exact_mcnemar_p"
].to_numpy()

order = np.argsort(pvalues)

adjusted = np.empty(
    len(pvalues)
)

running = 0.0

for rank, index in enumerate(order):

    candidate = min(
        1.0,
        (len(pvalues) - rank)
        * pvalues[index]
    )

    running = max(
        running,
        candidate
    )

    adjusted[index] = running

stats["holm_adjusted_p"] = adjusted

stats.to_csv(
    TABLES /
    "Table_48D_Paired_Statistical_Tests.csv",
    index=False
)

# =============================================================================
# 15. CATEGORY-SPECIFIC PERFORMANCE
# =============================================================================

category_rows = []

for model_name in models:

    for encoding in [
        "Original",
        "Normalized"
    ]:

        for category in [
            "RVRA",
            "RVFA",
            "FVRA",
            "FVFA"
        ]:

            subset = pred[
                (pred["encoding"] == encoding)
                & (pred["category"] == category)
            ]

            y = subset[
                "binary_label"
            ].astype(int).to_numpy()

            probability = subset[
                f"{model_name}_probability"
            ].to_numpy()

            prediction = (
                probability >= THRESHOLDS[model_name]
            ).astype(int)

            category_rows.append({
                "model": model_name,
                "encoding": encoding,
                "category": category,
                "n": len(subset),
                "correct": int(
                    (prediction == y).sum()
                ),
                "category_accuracy": float(
                    (prediction == y).mean()
                ),
                "mean_manipulation_probability": float(
                    probability.mean()
                )
            })

category_metrics = pd.DataFrame(
    category_rows
)

category_metrics.to_csv(
    TABLES /
    "Table_48E_Category_Specific_Performance.csv",
    index=False
)

# =============================================================================
# 16. PUBLICATION-READY FIGURES
# =============================================================================

print("\nSTEP 12 — CREATING FIGURES")

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 140,
    "savefig.dpi": 300
})

for model_name, wide in paired_tables.items():

    fig, ax = plt.subplots(
        figsize=(6.5, 5.5)
    )

    for category in [
        "RVRA",
        "RVFA",
        "FVRA",
        "FVFA"
    ]:

        subset = wide[
            wide["category"] == category
        ]

        ax.scatter(
            subset["Original"],
            subset["Normalized"],
            label=category,
            s=48,
            alpha=0.8
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        linewidth=1
    )

    ax.axvline(
        THRESHOLDS[model_name],
        linestyle=":",
        color="black",
        linewidth=1
    )

    ax.axhline(
        THRESHOLDS[model_name],
        linestyle=":",
        color="black",
        linewidth=1
    )

    ax.set_xlabel(
        "Original manipulation probability"
    )

    ax.set_ylabel(
        "Normalized manipulation probability"
    )

    ax.set_xlim(
        -0.02,
        1.02
    )

    ax.set_ylim(
        -0.02,
        1.02
    )

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.legend(
        title="Manipulation category",
        fontsize=9
    )

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FIGURES /
            f"Figure_48A_{model_name}_Paired_Probability_Stability.{extension}",
            bbox_inches="tight"
        )

    plt.close(fig)

# =============================================================================
# 17. FINAL REPRODUCIBILITY AUDIT
# =============================================================================

summary = {
    "experiment": (
        "Paired audiovisual encoding normalization"
    ),
    "project": "SMD-Net V2",
    "dataset": "FakeAVCeleb v1.2",
    "selected_test_videos": 48,
    "video_conditions": 2,
    "video_level_predictions": len(pred),
    "window_level_predictions": len(window_df),
    "models": list(models.keys()),
    "notebook": str(NOTEBOOK),
    "notebook_sha256": NOTEBOOK_SHA256,
    "original_code_cell_index": SOURCE_INDEX,
    "window_duration_sec": WINDOW_SEC,
    "windows_per_video": 5,
    "window_fractions": WINDOW_FRACTIONS.tolist(),
    "aggregation": "mean of five sigmoid probabilities",
    "thresholds": THRESHOLDS,
    "checkpoint_metadata": checkpoint_metadata,
    "decoder_statistics": DECODER_STATS,
    "normalization": (
        "H.264 CRF18 video and AAC 16kHz mono audio"
    ),
    "training_performed": False,
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "limitations": [
        "Small balanced controlled test subset",
        "Not an independent external dataset",
        "Video and audio encoding were both modified",
        "Bootstrap confidence intervals are video-level",
        "Original-video prediction consistency with frozen "
        "test outputs requires independent verification"
    ]
}

AUDIT_PATH = (
    LOGS /
    "Cell48_Final_Inference_Audit.json"
)

with open(
    AUDIT_PATH,
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        default=str
    )

# =============================================================================
# 18. DISPLAY FINAL RESULTS
# =============================================================================

print("\n" + "=" * 90)
print("CELL 48 — PAIRED INFERENCE COMPLETED")
print("=" * 90)

print("\nPERFORMANCE TABLE")
print(
    metrics[
        [
            "model",
            "encoding",
            "threshold_type",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "TN",
            "FP",
            "FN",
            "TP"
        ]
    ].to_string(index=False)
)

print("\nPAIRED PREDICTION STABILITY")
print(
    stability.to_string(index=False)
)

print("\nPAIRED STATISTICAL TESTS")
print(
    stats.to_string(index=False)
)

print("\nCATEGORY-SPECIFIC PERFORMANCE")
print(
    category_metrics.to_string(index=False)
)

print("\nOUTPUT FILES")
print("Predictions:", PREDICTION_FILE)
print("Window predictions:", WINDOW_FILE)
print("Tables:", TABLES)
print("Figures:", FIGURES)
print("Audit:", AUDIT_PATH)

print("\nTraining performed: NO")
print("Dataset downloaded: NO")

print("=" * 90)