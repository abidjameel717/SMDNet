# =============================================================================
# CELL 53 — FINAL FROZEN-PROTOCOL AMP ROBUSTNESS VERIFICATION
# SMD-Net V2 | Scientific Reports
#
# 48 paired videos x 5 conditions x 2 frozen models
#
# Conditions:
#   Original
#   Container_Only
#   Video_Only
#   Audio_Only
#   Combined
#
# Full SSL: 5-window batch + CUDA AMP
# NoSSL:    per-window inference + CUDA AMP
#
# NO RETRAINING
# NO DATASET DOWNLOAD
# NO VIDEO RE-ENCODING
# NO THRESHOLD RETUNING
#
# Includes:
# - Media-file discovery and validation
# - Checkpoint and notebook integrity checks
# - Resumable inference
# - Original-condition frozen-prediction gate
# - Five-condition metrics
# - Category-specific performance
# - Paired McNemar tests and Holm correction
# - Prediction stability
# - Publication figures and final audit
# =============================================================================

import ast
import json
import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import cv2
import matplotlib.pyplot as plt

from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from scipy.stats import binomtest
from google.colab import drive

print("=" * 90)
print("CELL 53 — FINAL AMP-CONSISTENT ROBUSTNESS EXPERIMENT")
print("=" * 90)

# =============================================================================
# 1. PROJECT CONFIGURATION
# =============================================================================

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/SMDNet_V2_ScientificReports")
EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"
RESULTS = EXP / "Results"

OUT = RESULTS / "Cell53_AMP_Robustness"
TABLES = OUT / "Tables"
FIGURES = OUT / "Figures"

for folder in [OUT, TABLES, FIGURES, LOGS]:
    folder.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("Enable a T4 GPU before running Cell 53.")

DEVICE = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

MANIFEST_PATH = LOGS / "Cell45_Processing_Manifest.csv"
CELL48_SIGNATURE = LOGS / "Cell48_Run_Signature.json"
CELL52_PATH = (
    RESULTS /
    "Cell52_Mixed_Precision_Verification/"
    "Cell52_Mixed_Precision_Video_Predictions.csv"
)

CHECKPOINTS = {
    "Full_SSL": (
        ROOT / "04_Checkpoints/"
        "Full_SSL_Initialized_Fast/"
        "smdnet_v2_full_best.pt"
    ),
    "NoSSL": (
        ROOT / "04_Checkpoints/"
        "NoSSL_Fast/"
        "smdnet_v2_nossl_best.pt"
    )
}

FROZEN = {
    "Full_SSL": (
        ROOT / "05_Predictions/"
        "smdnet_v2_final_test_5window_predictions.csv",
        "probability_manipulated"
    ),
    "NoSSL": (
        ROOT / "05_Predictions/"
        "smdnet_v2_nossl_test_5window_predictions.csv",
        "nossl_probability"
    )
}

THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

CONDITIONS = [
    "Original",
    "Container_Only",
    "Video_Only",
    "Audio_Only",
    "Combined"
]

WINDOW_SEC = 0.8
FRACTIONS = np.array(
    [0.0, 0.25, 0.5, 0.75, 1.0],
    dtype=np.float64
)

STRICT_TOLERANCE = 1e-4

# =============================================================================
# 2. HELPERS
# =============================================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def normalize_key(value):
    return str(value).replace("\\", "/").lstrip("./")


def run_command(args):
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True
    )
    if proc.returncode:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(map(str, args))
            + "\n"
            + proc.stderr[-2000:]
        )
    return proc.stdout


def media_duration(path):
    result = run_command([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ])
    value = float(result.strip())

    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(f"Invalid duration: {path}")

    return value


def save_csv_atomic(data, destination):
    temp = Path("/content") / (
        destination.stem + ".temporary.csv"
    )
    pd.DataFrame(data).to_csv(temp, index=False)
    shutil.copy2(temp, destination)


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    m = len(values)
    order = np.argsort(values)
    adjusted = np.empty(m, dtype=float)

    running = 0.0

    for rank, index in enumerate(order):
        candidate = min(
            1.0,
            (m - rank) * values[index]
        )
        running = max(running, candidate)
        adjusted[index] = running

    return adjusted


# =============================================================================
# 3. LOAD FROZEN COHORT
# =============================================================================

print("\nSTEP 3 — LOADING THE FROZEN 48-VIDEO COHORT")

for path in [
    MANIFEST_PATH,
    CELL48_SIGNATURE,
    CELL52_PATH
]:
    if not path.is_file():
        raise FileNotFoundError(path)

manifest = pd.read_csv(MANIFEST_PATH)
sig48 = json.loads(CELL48_SIGNATURE.read_text())
cell52 = pd.read_csv(CELL52_PATH)

if len(manifest) != 48:
    raise RuntimeError("Expected exactly 48 videos.")

if manifest["relative_path"].duplicated().any():
    raise RuntimeError("Duplicate manifest relative paths.")

if manifest["category"].value_counts().to_dict() != {
    "RVRA": 12,
    "RVFA": 12,
    "FVRA": 12,
    "FVFA": 12
}:
    raise RuntimeError("Incorrect category distribution.")

if sig48["manifest_sha256"] != sha256_file(MANIFEST_PATH):
    raise RuntimeError("Manifest changed since Cell 48.")

if sig48["thresholds"] != THRESHOLDS:
    raise RuntimeError("Frozen thresholds changed.")

manifest["relative_path"] = (
    manifest["relative_path"].map(normalize_key)
)

cell52["relative_path"] = (
    cell52["relative_path"].map(normalize_key)
)

if set(manifest["relative_path"]) != set(
    cell52["relative_path"]
):
    raise RuntimeError("Cell 52 cohort mismatch.")

print("Videos:", len(manifest))
print("Cell 52 reference: verified")

# =============================================================================
# 4. FIND EXISTING MEDIA FILES
# =============================================================================

print("\nSTEP 4 — LOCATING ALL FIVE EXISTING MEDIA CONDITIONS")

# Media directories are identified by their experimental roles.
# This avoids assuming a particular Cell 49 directory naming convention.

def locate_variant(relative_path, condition):

    rel = Path(relative_path)

    if condition == "Original":

        match = manifest.loc[
            manifest["relative_path"] == relative_path
        ]

        return Path(str(match.iloc[0]["original_path"]))

    if condition == "Container_Only":

        return (
            EXP / "Container_Only_Remux" /
            rel.with_suffix(".mkv")
        )

    if condition == "Combined":

        return (
            EXP / "Normalized_H264_CRF18_AAC" /
            rel
        )

    # Find variants generated by Cell 49.
    # Search for a matching relative suffix inside the experiment.
    # Reject files outside a clearly identified isolated condition.

    tokens = (
        ["video_only", "video-only", "videoonly"]
        if condition == "Video_Only"
        else ["audio_only", "audio-only", "audioonly"]
    )

    candidates = []

    for extension in [".mkv", ".mp4", ".mov"]:

        suffix = rel.with_suffix(extension)

        for candidate in EXP.rglob(suffix.name):

            if not candidate.is_file():
                continue

            full = normalize_key(candidate).lower()

            if not any(token in full for token in tokens):
                continue

            if "results" in candidate.parts:
                continue

            if not full.endswith(
                normalize_key(suffix).lower()
            ):
                continue

            candidates.append(candidate)

    unique = sorted(set(candidates))

    if len(unique) != 1:
        raise RuntimeError(
            f"\nCould not uniquely locate {condition} media:\n"
            f"Relative path: {relative_path}\n"
            f"Matches: {[str(x) for x in unique[:10]]}\n"
            "Check the Cell 49 media directory names."
        )

    return unique[0]


# Combined files may retain or change the original extension.
# Resolve from the Cell 45 manifest if the default path does not exist.

def locate_combined(relative_path, row):

    rel = Path(relative_path)

    candidates = [
        EXP / "Normalized_H264_CRF18_AAC" / rel,
        EXP / "Normalized_H264_CRF18_AAC" /
            rel.with_suffix(".mp4"),
        EXP / "Normalized_H264_CRF18_AAC" /
            rel.with_suffix(".mkv")
    ]

    for col in [
        "normalized_path",
        "output_path",
        "combined_path"
    ]:
        if col in row.index and pd.notna(row[col]):
            candidates.insert(0, Path(str(row[col])))

    matches = [
        p for p in dict.fromkeys(candidates)
        if p.is_file()
    ]

    if not matches:
        raise FileNotFoundError(
            f"Combined-normalized file missing: {relative_path}"
        )

    return matches[0]


media_rows = []

for index, row in manifest.iterrows():

    relative_path = row["relative_path"]

    paths = {}

    for condition in CONDITIONS:

        if condition == "Combined":
            path = locate_combined(relative_path, row)
        else:
            path = locate_variant(
                relative_path, condition
            )

        if not path.is_file():
            raise FileNotFoundError(
                f"{condition}: {path}"
            )

        paths[condition] = path

    original = paths["Original"]

    if "expected_sha256" in manifest.columns:

        expected = str(row["expected_sha256"]).lower()

        if sha256_file(original).lower() != expected:
            raise RuntimeError(
                f"Original checksum mismatch: {relative_path}"
            )

    for condition, path in paths.items():

        media_rows.append({
            "relative_path": relative_path,
            "category": row["category"],
            "binary_label": (
                0 if row["category"] == "RVRA" else 1
            ),
            "condition": condition,
            "media_path": str(path),
            "media_size_bytes": path.stat().st_size,
            "media_sha256": sha256_file(path)
        })

    print(
        f"[{index+1:02d}/48] Five media conditions found",
        flush=True
    )

media_df = pd.DataFrame(media_rows)

if len(media_df) != 240:
    raise RuntimeError("Expected 240 media records.")

MEDIA_MANIFEST = (
    OUT / "Cell53_Five_Condition_Media_Manifest.csv"
)

media_df.to_csv(MEDIA_MANIFEST, index=False)

print("\nAll 240 existing media files located.")

# =============================================================================
# 5. RECOVER ORIGINAL ARCHITECTURE
# =============================================================================

print("\nSTEP 5 — RECOVERING ORIGINAL MODEL AND DECODERS")

notebooks = sorted(
    ROOT.rglob("Video_forgery*.ipynb"),
    key=lambda p: (
        p.name != "Video_forgery (1).ipynb",
        -p.stat().st_size
    )
)

if not notebooks:
    raise FileNotFoundError("Original notebook missing.")

NOTEBOOK = notebooks[0]

if sha256_file(NOTEBOOK) != sig48["notebook_sha256"]:
    raise RuntimeError("Notebook hash mismatch.")

nb = json.loads(
    NOTEBOOK.read_text(encoding="utf-8")
)

cells = [
    "".join(c.get("source", []))
    for c in nb["cells"]
    if c.get("cell_type") == "code"
]

SOURCE_INDEX = sig48["source_code_cell_index"]

if SOURCE_INDEX != 49:
    raise RuntimeError("Unexpected architecture cell.")

source_tree = ast.parse(cells[SOURCE_INDEX])

required = [
    "preprocess_rgb_frame",
    "decode_visual_opencv_exact",
    "decode_visual_ffmpeg_exact_window",
    "decode_visual_segment",
    "decode_audio_segment",
    "VisualEncoder",
    "AudioEncoder",
    "ProjectionHead",
    "FusionClassifier",
    "SMDNetV2"
]

definitions = {
    node.name: node
    for node in source_tree.body
    if isinstance(node, (ast.FunctionDef, ast.ClassDef))
}

missing = [
    name for name in required
    if name not in definitions
]

if missing:
    raise RuntimeError(
        f"Missing notebook definitions: {missing}"
    )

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
    raise RuntimeError("FFmpeg not available.")

DECODER_STATS = {
    "opencv_success": 0,
    "ffmpeg_fallback": 0,
    "complete_failure": 0
}

for name in required:

    module = ast.Module(
        body=[definitions[name]],
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(
            module,
            f"{NOTEBOOK.name}:cell49:{name}",
            "exec"
        ),
        globals()
    )

print("Original model and decoder definitions restored.")

# =============================================================================
# 6. LOAD FROZEN MODELS
# =============================================================================

print("\nSTEP 6 — LOADING FROZEN CHECKPOINTS")

models = {}

for name, path in CHECKPOINTS.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    if (
        sha256_file(path)
        != sig48["checkpoint_sha256"][name]
    ):
        raise RuntimeError(
            f"Checkpoint hash mismatch: {name}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint.get("test_data_used") is not False:
        raise RuntimeError(
            f"Unexpected checkpoint provenance: {name}"
        )

    if (
        name == "NoSSL"
        and checkpoint.get("stageA_loaded") is not False
    ):
        raise RuntimeError("NoSSL provenance mismatch.")

    model = SMDNetV2(
        pretrained_visual=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    models[name] = model.to(DEVICE).eval()

    print(
        name,
        "| strict loading PASS",
        "| epoch",
        checkpoint.get("epoch")
    )

# =============================================================================
# 7. FROZEN PREDICTION REFERENCES
# =============================================================================

print("\nSTEP 7 — LOADING FROZEN TEST REFERENCES")

frozen_reference = {}

for name, (path, column) in FROZEN.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if (
        "relative_path" not in df.columns
        or column not in df.columns
    ):
        raise RuntimeError(
            f"Unexpected frozen prediction schema: {name}"
        )

    df["relative_path"] = (
        df["relative_path"].map(normalize_key)
    )

    if df["relative_path"].duplicated().any():
        raise RuntimeError(
            f"Duplicate frozen prediction paths: {name}"
        )

    frozen_reference[name] = (
        df.set_index("relative_path")[column]
        .astype(float)
        .to_dict()
    )

print("Frozen references loaded.")

# =============================================================================
# 8. RESUME SAFETY
# =============================================================================

print("\nSTEP 8 — PREPARING RESUMABLE INFERENCE")

PRED_PATH = (
    OUT / "Cell53_AMP_Five_Condition_Video_Predictions.csv"
)

WINDOW_PATH = (
    OUT / "Cell53_AMP_Five_Condition_Window_Predictions.csv"
)

SIGNATURE_PATH = (
    LOGS / "Cell53_Run_Signature.json"
)

signature = {
    "manifest_sha256": sha256_file(MANIFEST_PATH),
    "media_manifest_sha256": sha256_file(MEDIA_MANIFEST),
    "notebook_sha256": sha256_file(NOTEBOOK),
    "cell52_predictions_sha256": sha256_file(CELL52_PATH),
    "checkpoints": {
        name: sha256_file(path)
        for name, path in CHECKPOINTS.items()
    },
    "frozen_reference_sha256": {
        name: sha256_file(spec[0])
        for name, spec in FROZEN.items()
    },
    "thresholds": THRESHOLDS,
    "conditions": CONDITIONS,
    "window_seconds": WINDOW_SEC,
    "window_fractions": FRACTIONS.tolist(),
    "full_ssl": "CUDA AMP, five-window batch",
    "nossl": "CUDA AMP, one window per forward"
}

if SIGNATURE_PATH.exists():

    old_signature = json.loads(
        SIGNATURE_PATH.read_text()
    )

    if old_signature != signature:
        raise RuntimeError(
            "Cell 53 signature mismatch. "
            "Existing predictions cannot be mixed."
        )

else:

    if PRED_PATH.exists() or WINDOW_PATH.exists():
        raise RuntimeError(
            "Cell 53 predictions exist without a signature."
        )

    SIGNATURE_PATH.write_text(
        json.dumps(signature, indent=2)
    )

video_records = (
    pd.read_csv(PRED_PATH).to_dict("records")
    if PRED_PATH.exists()
    else []
)

window_records = (
    pd.read_csv(WINDOW_PATH).to_dict("records")
    if WINDOW_PATH.exists()
    else []
)

completed = {
    (
        str(record["relative_path"]),
        str(record["condition"])
    )
    for record in video_records
}

def save_progress():
    save_csv_atomic(video_records, PRED_PATH)
    save_csv_atomic(window_records, WINDOW_PATH)

# =============================================================================
# 9. AMP INFERENCE
# =============================================================================

print("\nSTEP 9 — RUNNING ORIGINAL-PROTOCOL AMP INFERENCE")

def infer_five_windows(path, starts):

    visual_windows = []
    audio_windows = []

    for start in starts:

        visual = decode_visual_segment(
            path,
            float(start),
            WINDOW_SEC,
            NUM_FRAMES
        )

        audio = decode_audio_segment(
            path,
            float(start),
            WINDOW_SEC
        )

        if tuple(visual.shape) != (16, 3, 224, 224):
            raise RuntimeError(
                f"Unexpected visual shape: {tuple(visual.shape)}"
            )

        if tuple(audio.shape) != (1, 128, 81):
            raise RuntimeError(
                f"Unexpected audio shape: {tuple(audio.shape)}"
            )

        visual_windows.append(visual)
        audio_windows.append(audio)

    result = {}

    with torch.inference_mode():

        # Full SSL: five windows together.
        vbatch = torch.stack(
            visual_windows, dim=0
        ).to(DEVICE)

        abatch = torch.stack(
            audio_windows, dim=0
        ).to(DEVICE)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=True
        ):

            logits = models["Full_SSL"](
                vbatch,
                abatch
            )["logit"]

        result["Full_SSL"] = (
            torch.sigmoid(logits)
            .float()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        del vbatch, abatch

        # NoSSL: one window per forward pass.
        nossl_probs = []

        for visual, audio in zip(
            visual_windows,
            audio_windows
        ):

            v = visual.unsqueeze(0).to(DEVICE)
            a = audio.unsqueeze(0).to(DEVICE)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=True
            ):

                logit = models["NoSSL"](
                    v, a
                )["logit"]

            probability = float(
                torch.sigmoid(logit)
                .detach()
                .cpu()
                .item()
            )

            nossl_probs.append(probability)

            del v, a

        result["NoSSL"] = np.asarray(
            nossl_probs,
            dtype=np.float64
        )

    for name, probabilities in result.items():

        if len(probabilities) != 5:
            raise RuntimeError(
                f"{name}: expected five windows."
            )

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                f"{name}: nonfinite probability."
            )

    return result


# Run original condition first, so its frozen-reference agreement
# is established before processing transformed conditions.

start_time = time.time()

for condition in CONDITIONS:

    print("\nCONDITION:", condition)

    for index, row in manifest.iterrows():

        relative_path = row["relative_path"]

        key = (
            relative_path,
            condition
        )

        if key in completed:
            print(
                f"[{index+1:02d}/48] Already completed",
                flush=True
            )
            continue

        selected = media_df[
            (media_df["relative_path"] == relative_path)
            & (media_df["condition"] == condition)
        ]

        if len(selected) != 1:
            raise RuntimeError(
                f"Missing media record: {key}"
            )

        path = Path(
            selected.iloc[0]["media_path"]
        )

        # Anchor all conditions to the ORIGINAL media duration.
        original_path = Path(
            str(row["original_path"])
        )

        original_duration = media_duration(
            original_path
        )

        starts = FRACTIONS * max(
            0.0,
            original_duration - WINDOW_SEC
        )

        probabilities = infer_five_windows(
            path,
            starts
        )

        record = {
            "relative_path": relative_path,
            "category": str(row["category"]),
            "binary_label": (
                0 if row["category"] == "RVRA" else 1
            ),
            "condition": condition,
            "original_duration_sec": original_duration
        }

        for name in ["Full_SSL", "NoSSL"]:

            mean_probability = float(
                np.mean(probabilities[name])
            )

            record[
                f"{name}_probability"
            ] = mean_probability

            record[
                f"{name}_prediction"
            ] = int(
                mean_probability >= THRESHOLDS[name]
            )

            for window_id, (start, probability) in enumerate(
                zip(starts, probabilities[name])
            ):

                window_records.append({
                    "relative_path": relative_path,
                    "category": str(row["category"]),
                    "condition": condition,
                    "model": name,
                    "window_id": window_id,
                    "start_sec": float(start),
                    "probability": float(probability)
                })

        # Verify original AMP reproduction immediately.
        if condition == "Original":

            for name in ["Full_SSL", "NoSSL"]:

                frozen_probability = frozen_reference[
                    name
                ].get(relative_path)

                if frozen_probability is None:
                    raise RuntimeError(
                        f"Missing frozen reference: {relative_path}"
                    )

                difference = abs(
                    record[f"{name}_probability"]
                    - frozen_probability
                )

                if difference > STRICT_TOLERANCE:
                    raise RuntimeError(
                        f"Original AMP reproduction FAILED:\n"
                        f"Model: {name}\n"
                        f"Video: {relative_path}\n"
                        f"Difference: {difference:.10f}"
                    )

        video_records.append(record)
        completed.add(key)

        save_progress()

        print(
            f"[{index+1:02d}/48] "
            f"Full SSL={record['Full_SSL_probability']:.6f} | "
            f"NoSSL={record['NoSSL_probability']:.6f}",
            flush=True
        )

print(
    "\nInference minutes:",
    round((time.time() - start_time) / 60, 2)
)

predictions = pd.read_csv(PRED_PATH)
windows = pd.read_csv(WINDOW_PATH)

if len(predictions) != 240:
    raise RuntimeError(
        f"Expected 240 video-condition records, "
        f"found {len(predictions)}."
    )

if len(windows) != 2400:
    raise RuntimeError(
        f"Expected 2400 window-model records, "
        f"found {len(windows)}."
    )

if predictions.duplicated(
    ["relative_path", "condition"]
).any():
    raise RuntimeError("Duplicate video-condition predictions.")

# =============================================================================
# 10. ORIGINAL AMP REPRODUCIBILITY
# =============================================================================

print("\nSTEP 10 — VERIFYING ORIGINAL FROZEN REPRODUCTION")

original_pred = predictions[
    predictions["condition"] == "Original"
]

repro_rows = []

for name in ["Full_SSL", "NoSSL"]:

    diffs = []

    for _, row in original_pred.iterrows():

        reference = frozen_reference[name][
            row["relative_path"]
        ]

        difference = abs(
            row[f"{name}_probability"]
            - reference
        )

        diffs.append(difference)

    diffs = np.asarray(diffs)

    repro_rows.append({
        "model": name,
        "n": len(diffs),
        "mean_absolute_difference": float(
            diffs.mean()
        ),
        "max_absolute_difference": float(
            diffs.max()
        ),
        "within_1e4": int(
            (diffs <= 1e-4).sum()
        ),
        "strict_reproduction_pass": bool(
            np.all(diffs <= 1e-4)
        )
    })

repro = pd.DataFrame(repro_rows)

repro.to_csv(
    TABLES /
    "Table_53A_Frozen_Protocol_Reproducibility.csv",
    index=False
)

if not repro["strict_reproduction_pass"].all():
    raise RuntimeError(
        "Original AMP reproduction did not pass."
    )

print(repro.to_string(index=False))

# =============================================================================
# 11. FIVE-CONDITION PERFORMANCE
# =============================================================================

print("\nSTEP 11 — CALCULATING FIVE-CONDITION PERFORMANCE")

metric_rows = []
category_rows = []

for name in ["Full_SSL", "NoSSL"]:

    for condition in CONDITIONS:

        sub = predictions[
            predictions["condition"] == condition
        ]

        y = sub[
            "binary_label"
        ].astype(int).to_numpy()

        probabilities = sub[
            f"{name}_probability"
        ].to_numpy()

        pred = (
            probabilities >= THRESHOLDS[name]
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            pred,
            labels=[0, 1]
        ).ravel()

        metric_rows.append({
            "model": name,
            "condition": condition,
            "n": len(sub),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(
                y, pred
            ),
            "macro_f1": f1_score(
                y, pred,
                average="macro",
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y, probabilities
            ),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        })

        for category in [
            "RVRA", "RVFA", "FVRA", "FVFA"
        ]:

            cat = sub[
                sub["category"] == category
            ]

            yc = cat[
                "binary_label"
            ].astype(int).to_numpy()

            pc = (
                cat[f"{name}_probability"].to_numpy()
                >= THRESHOLDS[name]
            ).astype(int)

            category_rows.append({
                "model": name,
                "condition": condition,
                "category": category,
                "correct": int(
                    (pc == yc).sum()
                ),
                "n": len(cat),
                "category_accuracy": float(
                    (pc == yc).mean()
                )
            })

metrics = pd.DataFrame(metric_rows)
categories = pd.DataFrame(category_rows)

metrics.to_csv(
    TABLES /
    "Table_53B_Five_Condition_AMP_Performance.csv",
    index=False
)

categories.to_csv(
    TABLES /
    "Table_53C_Category_Specific_AMP_Performance.csv",
    index=False
)

# =============================================================================
# 12. PAIRED STATISTICAL TESTS
# =============================================================================

print("\nSTEP 12 — EXACT PAIRED TESTS WITH HOLM CORRECTION")

stat_rows = []
rng = np.random.default_rng(20261010)

for name in ["Full_SSL", "NoSSL"]:

    wide = predictions.pivot(
        index="relative_path",
        columns="condition",
        values=f"{name}_probability"
    )

    labels = (
        predictions.drop_duplicates("relative_path")
        .set_index("relative_path")["binary_label"]
        .astype(int)
    )

    wide = wide.join(labels)

    y = wide[
        "binary_label"
    ].to_numpy()

    original_prob = wide[
        "Original"
    ].to_numpy()

    original_pred = (
        original_prob >= THRESHOLDS[name]
    ).astype(int)

    original_correct = (
        original_pred == y
    ).astype(int)

    for condition in CONDITIONS[1:]:

        transformed_prob = wide[
            condition
        ].to_numpy()

        transformed_pred = (
            transformed_prob >= THRESHOLDS[name]
        ).astype(int)

        transformed_correct = (
            transformed_pred == y
        ).astype(int)

        b = int(
            (
                (original_correct == 1)
                & (transformed_correct == 0)
            ).sum()
        )

        c = int(
            (
                (original_correct == 0)
                & (transformed_correct == 1)
            ).sum()
        )

        discordant = b + c

        p = (
            float(
                binomtest(
                    min(b, c),
                    discordant,
                    0.5
                ).pvalue
            )
            if discordant else 1.0
        )

        differences = (
            transformed_correct
            - original_correct
        )

        bootstrap = np.empty(
            5000,
            dtype=float
        )

        for k in range(5000):

            sample = rng.integers(
                0, len(y), len(y)
            )

            bootstrap[k] = differences[
                sample
            ].mean()

        lower, upper = np.quantile(
            bootstrap,
            [0.025, 0.975]
        )

        probability_delta = (
            transformed_prob
            - original_prob
        )

        stat_rows.append({
            "model": name,
            "comparison": (
                f"{condition}_vs_Original"
            ),
            "n_pairs": len(y),
            "accuracy_difference": float(
                differences.mean()
            ),
            "bootstrap_95ci_lower": float(lower),
            "bootstrap_95ci_upper": float(upper),
            "original_correct_transformed_wrong": b,
            "original_wrong_transformed_correct": c,
            "exact_mcnemar_p": p,
            "prediction_flips": int(
                (original_pred != transformed_pred).sum()
            ),
            "mean_probability_change": float(
                probability_delta.mean()
            ),
            "mean_absolute_probability_change": float(
                np.abs(probability_delta).mean()
            )
        })

stats = pd.DataFrame(stat_rows)

# One prespecified family of eight tests:
# four transformed conditions x two models.
stats["holm_adjusted_p"] = holm_adjust(
    stats["exact_mcnemar_p"].to_numpy()
)

stats.to_csv(
    TABLES /
    "Table_53D_Paired_McNemar_Holm_Eight_Tests.csv",
    index=False
)

# =============================================================================
# 13. FIGURES
# =============================================================================

print("\nSTEP 13 — GENERATING PUBLICATION FIGURES")

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 140,
    "savefig.dpi": 300
})

fig, ax = plt.subplots(
    figsize=(10, 5.5)
)

x = np.arange(len(CONDITIONS))
width = 0.35

for offset, name in [
    (-width / 2, "Full_SSL"),
    (width / 2, "NoSSL")
]:

    values = [
        100 * metrics.loc[
            (metrics["model"] == name)
            & (metrics["condition"] == condition),
            "accuracy"
        ].iloc[0]
        for condition in CONDITIONS
    ]

    bars = ax.bar(
        x + offset,
        values,
        width,
        label=name.replace("_", " ")
    )

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{value:.1f}",
            ha="center",
            fontsize=9
        )

ax.set_xticks(x)
ax.set_xticklabels([
    "Original",
    "Container only",
    "Video only",
    "Audio only",
    "Combined"
])

ax.set_ylabel("Detection accuracy (%)")
ax.set_ylim(0, 109)
ax.grid(axis="y", alpha=0.2)
ax.legend()
fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        FIGURES /
        f"Figure_53A_AMP_Five_Condition_Accuracy.{ext}",
        bbox_inches="tight"
    )

plt.close(fig)

# Category-specific heatmap for each model.
for name in ["Full_SSL", "NoSSL"]:

    pivot = categories[
        categories["model"] == name
    ].pivot(
        index="category",
        columns="condition",
        values="category_accuracy"
    )

    pivot = pivot.loc[
        ["RVRA", "RVFA", "FVRA", "FVFA"],
        CONDITIONS
    ]

    fig, ax = plt.subplots(
        figsize=(9, 4.5)
    )

    image = ax.imshow(
        pivot.to_numpy(),
        vmin=0,
        vmax=1,
        cmap="Blues",
        aspect="auto"
    )

    ax.set_xticks(
        range(len(CONDITIONS))
    )

    ax.set_xticklabels([
        "Original",
        "Container",
        "Video",
        "Audio",
        "Combined"
    ])

    ax.set_yticks(range(4))
    ax.set_yticklabels(
        pivot.index
    )

    for i in range(4):
        for j in range(5):

            value = pivot.iloc[i, j]

            ax.text(
                j, i,
                f"{100*value:.1f}%",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value < 0.55
                    else "black"
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Category accuracy"
    )

    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(
            FIGURES /
            f"Figure_53B_{name}_Category_Heatmap.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

# =============================================================================
# 14. FINAL AUDIT
# =============================================================================

audit = {
    "experiment": (
        "Final frozen-protocol mixed-precision "
        "audiovisual encoding robustness"
    ),
    "dataset": "FakeAVCeleb v1.2",
    "cohort_videos": 48,
    "conditions": CONDITIONS,
    "video_condition_records": len(predictions),
    "window_model_records": len(windows),
    "models": [
        "Full_SSL",
        "NoSSL"
    ],
    "thresholds": THRESHOLDS,
    "full_ssl_inference": (
        "CUDA AMP with five-window batch"
    ),
    "nossl_inference": (
        "CUDA AMP with one-window forwards"
    ),
    "original_reproduction": repro.to_dict(
        orient="records"
    ),
    "statistical_correction": (
        "Holm adjustment across eight paired "
        "model-condition comparisons"
    ),
    "notebook_sha256": sha256_file(NOTEBOOK),
    "manifest_sha256": sha256_file(MANIFEST_PATH),
    "checkpoint_sha256": {
        name: sha256_file(path)
        for name, path in CHECKPOINTS.items()
    },
    "limitations": [
        "Small 48-video selected subset",
        "Original dataset contains codec-label confounding",
        "No independent external validation",
        "Container changes may affect decoding timestamps",
        "The same original-duration window starts are "
        "used for all encoding conditions",
        "Paired video bootstrap does not account "
        "for possible identity clustering",
        "Holm correction applies to the eight "
        "specified comparisons only"
    ],
    "training_performed": False,
    "dataset_download_performed": False,
    "video_reencoding_performed": False,
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

AUDIT_PATH = (
    LOGS /
    "Cell53_Final_AMP_Robustness_Audit.json"
)

AUDIT_PATH.write_text(
    json.dumps(
        audit,
        indent=2,
        default=str
    )
)

# =============================================================================
# 15. FINAL REPORT
# =============================================================================

print("\n" + "=" * 90)
print("CELL 53 — COMPLETED")
print("=" * 90)

print("\nORIGINAL FROZEN-PROTOCOL REPRODUCIBILITY")
print(repro.to_string(index=False))

print("\nFIVE-CONDITION AMP PERFORMANCE")
print(
    metrics[
        [
            "model",
            "condition",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "TN", "FP", "FN", "TP"
        ]
    ].to_string(index=False)
)

print("\nCATEGORY-SPECIFIC AMP PERFORMANCE")
print(
    categories[
        [
            "model",
            "condition",
            "category",
            "correct",
            "n",
            "category_accuracy"
        ]
    ].to_string(index=False)
)

print("\nPAIRED STATISTICAL TESTS — HOLM CORRECTED")
print(
    stats[
        [
            "model",
            "comparison",
            "accuracy_difference",
            "bootstrap_95ci_lower",
            "bootstrap_95ci_upper",
            "exact_mcnemar_p",
            "holm_adjusted_p",
            "prediction_flips"
        ]
    ].to_string(index=False)
)

print("\nOUTPUT DIRECTORY:", OUT)
print("TABLES:", TABLES)
print("FIGURES:", FIGURES)
print("AUDIT:", AUDIT_PATH)

print("\nTraining: NO")
print("Dataset download: NO")
print("Media re-encoding: NO")

print("=" * 90)