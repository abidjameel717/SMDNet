# =============================================================================
# CELL 49 — ISOLATED VIDEO / AUDIO ENCODING ROBUSTNESS
# SMD-Net V2 | Scientific Reports
#
# Conditions:
#   Original       : existing Cell 48 predictions
#   Video_Only     : H.264 CRF18 video + copied original audio
#   Audio_Only     : copied original video + AAC 16kHz mono audio
#   Combined       : existing Cell 48 predictions
#
# Models: Full SSL and NoSSL (best frozen checkpoints)
# Inference: original notebook architecture and decoders, 5 windows/video
#
# STANDALONE | RESUMABLE | NO TRAINING | NO DATASET DOWNLOAD
# =============================================================================

import os
import sys
import ast
import json
import time
import hashlib
import shutil
import subprocess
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
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix
)
from scipy.stats import binomtest
from google.colab import drive

# =============================================================================
# 1. MOUNT GOOGLE DRIVE
# =============================================================================

print("=" * 90)
print("CELL 49 — ISOLATED AUDIOVISUAL ENCODING EXPERIMENT")
print("=" * 90)

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

if not ROOT.is_dir():
    raise FileNotFoundError(f"Project not found: {ROOT}")

if not torch.cuda.is_available():
    raise RuntimeError(
        "Please enable a T4 GPU in Colab runtime settings."
    )

DEVICE = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))

EXP = ROOT / "10_Codec_Normalization_Experiment"

LOGS = EXP / "Logs"
RESULTS = EXP / "Results"

VARIANTS = EXP / "Isolated_Encoding_Variants"
VIDEO_DIR = VARIANTS / "Video_Only"
AUDIO_DIR = VARIANTS / "Audio_Only"

OUT = RESULTS / "Cell49_Isolated_Encoding"
TABLES = OUT / "Tables"
FIGURES = OUT / "Figures"

for folder in [
    LOGS, VIDEO_DIR, AUDIO_DIR, OUT, TABLES, FIGURES
]:
    folder.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = LOGS / "Cell45_Processing_Manifest.csv"

CELL48_PRED = (
    RESULTS / "Cell48_Paired_Video_Predictions.csv"
)

CELL48_SIGNATURE = LOGS / "Cell48_Run_Signature.json"

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError("Cell 45 manifest missing.")

if not CELL48_PRED.is_file():
    raise FileNotFoundError(
        "Cell 48 predictions missing. Complete Cell 48 first."
    )

if not CELL48_SIGNATURE.is_file():
    raise FileNotFoundError(
        "Cell 48 run signature missing."
    )

manifest = pd.read_csv(MANIFEST_PATH)
previous = pd.read_csv(CELL48_PRED)

if len(manifest) != 48:
    raise RuntimeError("Expected exactly 48 selected videos.")

if len(previous) != 96:
    raise RuntimeError("Expected 96 Cell 48 video predictions.")

if not manifest["relative_path"].is_unique:
    raise RuntimeError("Duplicate paths in Cell 45 manifest.")

if previous.duplicated(
    ["relative_path", "encoding"]
).any():
    raise RuntimeError("Duplicate Cell 48 predictions.")

if not manifest["status"].eq("complete").all():
    raise RuntimeError("Cell 45 manifest is incomplete.")

expected_categories = {
    "RVRA": 12,
    "RVFA": 12,
    "FVRA": 12,
    "FVFA": 12
}

if manifest["category"].value_counts().to_dict() != expected_categories:
    raise RuntimeError("Unexpected cohort distribution.")

print("Selected test videos:", len(manifest))
print("Existing Cell 48 predictions:", len(previous))

# =============================================================================
# 2. UTILITIES
# =============================================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def run_command(command):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )
    if result.returncode:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(map(str, command))
            + "\n"
            + result.stderr[-2000:]
        )
    return result

def probe(path):
    result = run_command([
        "ffprobe", "-v", "error",
        "-show_streams", "-show_format",
        "-of", "json", str(path)
    ])
    return json.loads(result.stdout)

def streams_of(info, kind):
    return [
        stream for stream in info.get("streams", [])
        if stream.get("codec_type") == kind
    ]

def duration_of(path):
    info = probe(path)
    duration = float(info["format"]["duration"])
    if not np.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Invalid duration: {path}")
    return duration

def safe_relative(value):
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe path: {value}")
    return path

# =============================================================================
# 3. VERIFY CELL 48 PROVENANCE
# =============================================================================

print("\nSTEP 3 — VERIFYING PREVIOUS EXPERIMENT")

cell48_signature = json.loads(
    CELL48_SIGNATURE.read_text()
)

if cell48_signature["manifest_sha256"] != sha256_file(MANIFEST_PATH):
    raise RuntimeError(
        "Cell 48 used a different cohort manifest."
    )

if set(previous["encoding"]) != {"Original", "Normalized"}:
    raise RuntimeError("Unexpected Cell 48 encoding labels.")

for relative, group in previous.groupby("relative_path"):
    if set(group["encoding"]) != {"Original", "Normalized"}:
        raise RuntimeError(f"Incomplete pair: {relative}")

if set(previous["relative_path"]) != set(manifest["relative_path"]):
    raise RuntimeError("Cell 48 and Cell 45 cohorts differ.")

THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

if cell48_signature["thresholds"] != THRESHOLDS:
    raise RuntimeError("Cell 48 thresholds differ.")

# =============================================================================
# 4. LOCATE ORIGINAL NOTEBOOK
# =============================================================================

print("\nSTEP 4 — LOADING ORIGINAL NOTEBOOK DEFINITIONS")

notebooks = sorted(
    ROOT.rglob("Video_forgery*.ipynb"),
    key=lambda p: (
        p.name != "Video_forgery (1).ipynb",
        -p.stat().st_size
    )
)

if not notebooks:
    raise FileNotFoundError("Original notebook not found.")

NOTEBOOK = notebooks[0]
NOTEBOOK_HASH = sha256_file(NOTEBOOK)

if NOTEBOOK_HASH != cell48_signature["notebook_sha256"]:
    raise RuntimeError(
        "Notebook differs from the one used in Cell 48."
    )

with open(NOTEBOOK, "r", encoding="utf-8") as f:
    notebook = json.load(f)

code_cells = [
    "".join(cell.get("source", []))
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
]

SOURCE_INDEX = 49

if cell48_signature["source_code_cell_index"] != SOURCE_INDEX:
    raise RuntimeError("Unexpected Cell 48 architecture source.")

source = code_cells[SOURCE_INDEX]
tree = ast.parse(source)

required_names = [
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
    for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.ClassDef))
}

missing = [
    name for name in required_names
    if name not in definitions
]

if missing:
    raise RuntimeError(f"Missing original definitions: {missing}")

# =============================================================================
# 5. RESTORE ORIGINAL PREPROCESSING
# =============================================================================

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
    [0.485, 0.456, 0.406], dtype=np.float32
)
IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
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
    raise RuntimeError("FFmpeg not found.")

DECODER_STATS = {
    "opencv_success": 0,
    "ffmpeg_fallback": 0,
    "complete_failure": 0
}

for name in required_names:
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

print("Original architecture and decoders recovered.")

# =============================================================================
# 6. LOAD TRAINED MODELS
# =============================================================================

print("\nSTEP 6 — LOADING FROZEN MODELS")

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
checkpoint_info = {}

for name, path in CHECKPOINTS.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint_hash = sha256_file(path)

    if checkpoint_hash != cell48_signature["checkpoint_sha256"][name]:
        raise RuntimeError(
            f"Checkpoint differs from Cell 48: {name}"
        )

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if ckpt.get("test_data_used") is not False:
        raise RuntimeError(
            f"Unexpected test-use provenance: {name}"
        )

    if name == "NoSSL" and ckpt.get("stageA_loaded") is not False:
        raise RuntimeError("Unexpected NoSSL provenance.")

    model = SMDNetV2(pretrained_visual=False)

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True
    )

    model.to(DEVICE).eval()
    models[name] = model

    checkpoint_info[name] = {
        "sha256": checkpoint_hash,
        "epoch": ckpt.get("epoch"),
        "architecture_sha256": ckpt.get("architecture_sha256")
    }

    print(name, "| strict load PASS | epoch", ckpt.get("epoch"))

# =============================================================================
# 7. MEDIA GENERATION
# =============================================================================

print("\nSTEP 7 — CREATING ISOLATED ENCODING CONDITIONS")

def validate_variant(source, target, condition):

    if not target.is_file() or target.stat().st_size == 0:
        return False

    try:
        src = probe(source)
        dst = probe(target)

        sv = streams_of(src, "video")
        sa = streams_of(src, "audio")
        dv = streams_of(dst, "video")
        da = streams_of(dst, "audio")

        if not (
            len(sv) == len(sa) == len(dv) == len(da) == 1
        ):
            return False

        if condition == "Video_Only":
            return (
                dv[0].get("codec_name") == "h264"
                and da[0].get("codec_name") == sa[0].get("codec_name")
                and da[0].get("sample_rate") == sa[0].get("sample_rate")
            )

        if condition == "Audio_Only":
            return (
                dv[0].get("codec_name") == sv[0].get("codec_name")
                and dv[0].get("width") == sv[0].get("width")
                and dv[0].get("height") == sv[0].get("height")
                and da[0].get("codec_name") == "aac"
                and da[0].get("sample_rate") == "16000"
                and int(da[0].get("channels", 0)) == 1
            )

        return False

    except Exception:
        return False

def generate_variant(source, target, condition):

    target.parent.mkdir(parents=True, exist_ok=True)

    if validate_variant(source, target, condition):
        return "existing"

    temp = target.with_name(
        target.stem + ".temporary.mkv"
    )

    if temp.exists():
        temp.unlink()

    if condition == "Video_Only":

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-y", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-map_metadata", "-1",
            str(temp)
        ]

    elif condition == "Audio_Only":

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-y", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "16000",
            "-ac", "1",
            "-map_metadata", "-1",
            str(temp)
        ]

    else:
        raise ValueError(condition)

    try:
        run_command(command)

        if not validate_variant(source, temp, condition):
            raise RuntimeError(
                f"Invalid generated variant: {temp}"
            )

        temp.replace(target)

    except Exception:
        if temp.exists():
            temp.unlink()
        raise

    return "generated"

MEDIA_MANIFEST = LOGS / "Cell49_Media_Manifest.csv"

media_records = []

for i, row in manifest.iterrows():

    rel = safe_relative(row["relative_path"])
    source = Path(str(row["original_path"]))

    if not source.is_file():
        raise FileNotFoundError(source)

    if sha256_file(source).lower() != str(
        row["expected_sha256"]
    ).lower():
        raise RuntimeError(f"Original checksum mismatch: {rel}")

    for condition, directory in [
        ("Video_Only", VIDEO_DIR),
        ("Audio_Only", AUDIO_DIR)
    ]:

        target = directory / rel.with_suffix(".mkv")

        action = generate_variant(
            source, target, condition
        )

        media_records.append({
            "relative_path": rel.as_posix(),
            "category": str(row["category"]),
            "condition": condition,
            "original_path": str(source),
            "variant_path": str(target),
            "variant_sha256": sha256_file(target),
            "action": action,
            "status": "complete"
        })

        pd.DataFrame(media_records).to_csv(
            MEDIA_MANIFEST, index=False
        )

    print(
        f"[{i+1:02d}/48] Video-only and audio-only ready",
        flush=True
    )

media_df = pd.read_csv(MEDIA_MANIFEST)

assert len(media_df) == 96

print("\nAll 96 isolated encoding files prepared.")

# =============================================================================
# 8. VERIFY COPIED STREAM PACKETS
# =============================================================================

print("\nSTEP 8 — VERIFYING STREAM-COPY INTEGRITY")

def packet_fingerprint(path, stream_selector):

    # Hash the ordered packet payload hashes.
    # This tests preservation of compressed packet contents,
    # not equality of container timestamps or metadata.

    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", stream_selector,
        "-show_packets",
        "-show_entries", "packet=data_hash",
        "-show_data_hash", "sha256",
        "-of", "json",
        str(path)
    ]

    result = run_command(command)
    packets = json.loads(result.stdout).get("packets", [])

    hashes = [
        packet.get("data_hash", "")
        for packet in packets
    ]

    if not hashes or any(not x for x in hashes):
        raise RuntimeError(
            f"Unable to verify packet hashes: {path}"
        )

    digest = hashlib.sha256(
        "\n".join(hashes).encode("utf-8")
    ).hexdigest()

    return len(hashes), digest

integrity_records = []

for i, row in manifest.iterrows():

    rel = safe_relative(row["relative_path"])
    original = Path(str(row["original_path"]))

    video_only = VIDEO_DIR / rel.with_suffix(".mkv")
    audio_only = AUDIO_DIR / rel.with_suffix(".mkv")

    original_audio = packet_fingerprint(original, "a:0")
    copied_audio = packet_fingerprint(video_only, "a:0")

    original_video = packet_fingerprint(original, "v:0")
    copied_video = packet_fingerprint(audio_only, "v:0")

    audio_preserved = original_audio == copied_audio
    video_preserved = original_video == copied_video

    integrity_records.append({
        "relative_path": rel.as_posix(),
        "audio_packet_payload_preserved_in_video_only":
            audio_preserved,
        "video_packet_payload_preserved_in_audio_only":
            video_preserved,
        "original_audio_packets": original_audio[0],
        "copied_audio_packets": copied_audio[0],
        "original_video_packets": original_video[0],
        "copied_video_packets": copied_video[0]
    })

integrity_df = pd.DataFrame(integrity_records)

integrity_df.to_csv(
    TABLES / "Table_49A_Stream_Copy_Integrity.csv",
    index=False
)

if not (
    integrity_df[
        "audio_packet_payload_preserved_in_video_only"
    ].all()
    and integrity_df[
        "video_packet_payload_preserved_in_audio_only"
    ].all()
):
    raise RuntimeError(
        "Some copied stream packet payloads differ. "
        "Inspect Table_49A before running inference."
    )

print("All copied audio/video packet payloads verified.")

# =============================================================================
# 9. RUN SIGNATURE AND RESUME
# =============================================================================

print("\nSTEP 9 — PREPARING RESUMABLE INFERENCE")

PRED_FILE = OUT / "Cell49_Isolated_Video_Predictions.csv"
WINDOW_FILE = OUT / "Cell49_Isolated_Window_Predictions.csv"
SIGNATURE_FILE = LOGS / "Cell49_Run_Signature.json"

signature = {
    "cell48_signature_sha256": sha256_file(CELL48_SIGNATURE),
    "cell48_predictions_sha256": sha256_file(CELL48_PRED),
    "media_manifest_sha256": sha256_file(MEDIA_MANIFEST),
    "notebook_sha256": NOTEBOOK_HASH,
    "checkpoint_hashes": {
        k: v["sha256"]
        for k, v in checkpoint_info.items()
    },
    "window_sec": WINDOW_SEC,
    "window_fractions": [0, 0.25, 0.5, 0.75, 1],
    "thresholds": THRESHOLDS
}

# The media manifest's "action" field can change from
# generated to existing on reruns. Exclude that field
# from the signature so completed runs remain resumable.
stable_media = media_df.drop(
    columns=["action"],
    errors="ignore"
).sort_values(
    ["relative_path", "condition"]
).reset_index(drop=True)

signature["media_manifest_sha256"] = hashlib.sha256(
    stable_media.to_csv(index=False).encode("utf-8")
).hexdigest()

if SIGNATURE_FILE.exists():

    old = json.loads(SIGNATURE_FILE.read_text())

    if old != signature:
        raise RuntimeError(
            "Cell 49 run signature changed. "
            "Do not combine predictions from different runs."
        )

else:

    if PRED_FILE.exists() or WINDOW_FILE.exists():
        raise RuntimeError(
            "Previous Cell 49 predictions exist without "
            "a run signature."
        )

    SIGNATURE_FILE.write_text(
        json.dumps(signature, indent=2)
    )

if PRED_FILE.exists():
    predictions = pd.read_csv(PRED_FILE).to_dict("records")
else:
    predictions = []

if WINDOW_FILE.exists():
    window_predictions = pd.read_csv(WINDOW_FILE).to_dict("records")
else:
    window_predictions = []

done = {
    (str(r["relative_path"]), str(r["encoding"]))
    for r in predictions
}

def save_progress():

    for records, destination in [
        (predictions, PRED_FILE),
        (window_predictions, WINDOW_FILE)
    ]:

        temporary = Path("/content") / (
            destination.stem + ".tmp.csv"
        )

        pd.DataFrame(records).to_csv(
            temporary, index=False
        )

        shutil.copy2(temporary, destination)

# =============================================================================
# 10. EXACT FIVE-WINDOW INFERENCE
# =============================================================================

print("\nSTEP 10 — RUNNING FROZEN-MODEL INFERENCE")

FRACTIONS = np.array(
    [0.0, 0.25, 0.5, 0.75, 1.0],
    dtype=np.float64
)

def infer_video(path, starts):

    scores = {
        "Full_SSL": [],
        "NoSSL": []
    }

    windows = []

    with torch.inference_mode():

        for window_id, start in enumerate(starts):

            visual = decode_visual_segment(
                path, float(start)
            )

            audio = decode_audio_segment(
                path, float(start)
            )

            visual = visual.unsqueeze(0).to(DEVICE)
            audio = audio.unsqueeze(0).to(DEVICE)

            for model_name, model in models.items():

                output = model(visual, audio)

                probability = float(
                    torch.sigmoid(
                        output["logit"]
                    ).detach().cpu().reshape(-1)[0]
                )

                if not np.isfinite(probability):
                    raise RuntimeError(
                        "Non-finite inference probability."
                    )

                scores[model_name].append(probability)

                windows.append({
                    "model": model_name,
                    "window_id": window_id,
                    "start_sec": float(start),
                    "probability": probability
                })

            del visual, audio

    return scores, windows

start_time = time.time()

for i, row in manifest.iterrows():

    rel = safe_relative(row["relative_path"])
    original = Path(str(row["original_path"]))

    duration = duration_of(original)
    starts = FRACTIONS * max(0.0, duration - WINDOW_SEC)

    for condition, directory in [
        ("Video_Only", VIDEO_DIR),
        ("Audio_Only", AUDIO_DIR)
    ]:

        key = (rel.as_posix(), condition)

        if key in done:
            print(
                f"[{i+1:02d}/48] {condition}: already completed"
            )
            continue

        path = directory / rel.with_suffix(".mkv")

        scores, windows = infer_video(path, starts)

        record = {
            "relative_path": rel.as_posix(),
            "category": str(row["category"]),
            "binary_label": (
                0 if row["category"] == "RVRA" else 1
            ),
            "encoding": condition
        }

        for name in models:

            probability = float(np.mean(scores[name]))

            record[f"{name}_probability"] = probability
            record[f"{name}_prediction_frozen"] = int(
                probability >= THRESHOLDS[name]
            )
            record[f"{name}_prediction_05"] = int(
                probability >= 0.5
            )

        predictions.append(record)

        for window in windows:
            window_predictions.append({
                "relative_path": rel.as_posix(),
                "category": str(row["category"]),
                "encoding": condition,
                **window
            })

        save_progress()
        done.add(key)

        print(
            f"[{i+1:02d}/48] {condition:10s} | "
            f"Full SSL={record['Full_SSL_probability']:.6f} | "
            f"NoSSL={record['NoSSL_probability']:.6f}",
            flush=True
        )

    torch.cuda.empty_cache()

print(
    "\nInference time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

# =============================================================================
# 11. COMBINE ORIGINAL, ISOLATED, AND COMBINED CONDITIONS
# =============================================================================

print("\nSTEP 11 — ASSEMBLING FOUR-CONDITION RESULTS")

isolated = pd.read_csv(PRED_FILE)
window_df = pd.read_csv(WINDOW_FILE)

if len(isolated) != 96:
    raise RuntimeError(
        f"Expected 96 isolated predictions; got {len(isolated)}"
    )

if len(window_df) != 960:
    raise RuntimeError(
        f"Expected 960 isolated window predictions; got {len(window_df)}"
    )

baseline = previous.copy()

baseline["encoding"] = baseline["encoding"].replace({
    "Normalized": "Combined"
})

all_predictions = pd.concat(
    [baseline, isolated],
    ignore_index=True
)

conditions = [
    "Original",
    "Video_Only",
    "Audio_Only",
    "Combined"
]

if len(all_predictions) != 192:
    raise RuntimeError("Expected 192 video-condition records.")

if all_predictions.duplicated(
    ["relative_path", "encoding"]
).any():
    raise RuntimeError("Duplicate condition predictions.")

for _, group in all_predictions.groupby("relative_path"):
    if set(group["encoding"]) != set(conditions):
        raise RuntimeError("Incomplete four-condition comparison.")

ALL_PRED_FILE = (
    OUT / "Cell49_All_Four_Condition_Predictions.csv"
)

all_predictions.to_csv(
    ALL_PRED_FILE,
    index=False
)

print("Videos:", 48)
print("Conditions:", 4)
print("Video-condition records:", 192)

# =============================================================================
# 12. PERFORMANCE METRICS
# =============================================================================

print("\nSTEP 12 — CALCULATING PERFORMANCE")

metric_rows = []
category_rows = []

for model_name in models:

    for condition in conditions:

        subset = all_predictions[
            all_predictions["encoding"] == condition
        ]

        y = subset["binary_label"].astype(int).to_numpy()
        probabilities = subset[
            f"{model_name}_probability"
        ].to_numpy()

        for threshold_type, threshold in [
            ("Frozen", THRESHOLDS[model_name]),
            ("Default_0.5", 0.5)
        ]:

            predicted = (probabilities >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y, predicted, labels=[0, 1]
            ).ravel()

            metric_rows.append({
                "model": model_name,
                "condition": condition,
                "threshold_type": threshold_type,
                "threshold": threshold,
                "n": len(y),
                "accuracy": accuracy_score(y, predicted),
                "balanced_accuracy":
                    balanced_accuracy_score(y, predicted),
                "macro_f1": f1_score(
                    y, predicted, average="macro",
                    zero_division=0
                ),
                "roc_auc": roc_auc_score(y, probabilities),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp)
            })

        for category in expected_categories:

            cat = subset[
                subset["category"] == category
            ]

            labels = cat["binary_label"].astype(int).to_numpy()

            probabilities_cat = cat[
                f"{model_name}_probability"
            ].to_numpy()

            predicted_cat = (
                probabilities_cat >= THRESHOLDS[model_name]
            ).astype(int)

            category_rows.append({
                "model": model_name,
                "condition": condition,
                "category": category,
                "n": len(cat),
                "correct": int(
                    (predicted_cat == labels).sum()
                ),
                "category_accuracy": float(
                    (predicted_cat == labels).mean()
                ),
                "mean_manipulation_probability": float(
                    probabilities_cat.mean()
                )
            })

metrics = pd.DataFrame(metric_rows)
category_metrics = pd.DataFrame(category_rows)

metrics.to_csv(
    TABLES / "Table_49B_Four_Condition_Performance.csv",
    index=False
)

category_metrics.to_csv(
    TABLES / "Table_49C_Category_Performance.csv",
    index=False
)

# =============================================================================
# 13. PAIRED STATISTICAL TESTS
# =============================================================================

print("\nSTEP 13 — PAIRED STATISTICAL ANALYSIS")

rng = np.random.default_rng(20261010)

stats_rows = []
stability_rows = []

for model_name in models:

    wide = all_predictions.pivot(
        index="relative_path",
        columns="encoding",
        values=f"{model_name}_probability"
    )

    labels = (
        all_predictions
        .drop_duplicates("relative_path")
        .set_index("relative_path")[
            ["category", "binary_label"]
        ]
    )

    wide = wide.join(labels)

    y = wide["binary_label"].astype(int).to_numpy()

    original_prob = wide["Original"].to_numpy()

    original_prediction = (
        original_prob >= THRESHOLDS[model_name]
    ).astype(int)

    original_correct = (
        original_prediction == y
    ).astype(int)

    for condition in [
        "Video_Only",
        "Audio_Only",
        "Combined"
    ]:

        condition_prob = wide[condition].to_numpy()

        condition_prediction = (
            condition_prob >= THRESHOLDS[model_name]
        ).astype(int)

        condition_correct = (
            condition_prediction == y
        ).astype(int)

        accuracy_difference = float(
            condition_correct.mean()
            - original_correct.mean()
        )

        bootstrap = []

        for _ in range(5000):

            indices = rng.integers(
                0, len(y), len(y)
            )

            bootstrap.append(
                condition_correct[indices].mean()
                - original_correct[indices].mean()
            )

        ci_low, ci_high = np.quantile(
            bootstrap, [0.025, 0.975]
        )

        b = int(
            (
                (original_correct == 1)
                & (condition_correct == 0)
            ).sum()
        )

        c = int(
            (
                (original_correct == 0)
                & (condition_correct == 1)
            ).sum()
        )

        discordant = b + c

        p_value = (
            float(
                binomtest(
                    min(b, c),
                    n=discordant,
                    p=0.5
                ).pvalue
            )
            if discordant else 1.0
        )

        stats_rows.append({
            "model": model_name,
            "comparison": f"{condition}_vs_Original",
            "n_pairs": len(y),
            "accuracy_difference": accuracy_difference,
            "bootstrap_95ci_lower": float(ci_low),
            "bootstrap_95ci_upper": float(ci_high),
            "original_correct_condition_wrong": b,
            "original_wrong_condition_correct": c,
            "exact_mcnemar_p": p_value
        })

        delta = condition_prob - original_prob

        stability_rows.append({
            "model": model_name,
            "condition": condition,
            "n_pairs": len(y),
            "mean_probability_change": float(delta.mean()),
            "mean_absolute_probability_change":
                float(np.abs(delta).mean()),
            "median_absolute_probability_change":
                float(np.median(np.abs(delta))),
            "prediction_flips": int(
                (condition_prediction != original_prediction).sum()
            ),
            "prediction_flip_rate": float(
                (condition_prediction != original_prediction).mean()
            )
        })

stats = pd.DataFrame(stats_rows)

# Holm adjustment across all six model/condition comparisons.
pvalues = stats["exact_mcnemar_p"].to_numpy()
order = np.argsort(pvalues)

adjusted = np.empty(len(pvalues))
running = 0.0

for rank, index in enumerate(order):

    candidate = min(
        1.0,
        (len(pvalues) - rank) * pvalues[index]
    )

    running = max(running, candidate)
    adjusted[index] = running

stats["holm_adjusted_p"] = adjusted

stability = pd.DataFrame(stability_rows)

stats.to_csv(
    TABLES / "Table_49D_Paired_Statistical_Tests.csv",
    index=False
)

stability.to_csv(
    TABLES / "Table_49E_Prediction_Stability.csv",
    index=False
)

# =============================================================================
# 14. FIGURES
# =============================================================================

print("\nSTEP 14 — GENERATING PUBLICATION FIGURES")

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 140,
    "savefig.dpi": 300
})

frozen = metrics[
    metrics["threshold_type"] == "Frozen"
]

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(conditions))
width = 0.34

for offset, model_name in [
    (-width / 2, "Full_SSL"),
    (width / 2, "NoSSL")
]:

    values = [
        100 * frozen[
            (frozen["model"] == model_name)
            & (frozen["condition"] == condition)
        ]["accuracy"].iloc[0]
        for condition in conditions
    ]

    ax.bar(
        x + offset,
        values,
        width=width,
        label=model_name.replace("_", " ")
    )

ax.set_xticks(x)
ax.set_xticklabels([
    "Original",
    "Video only",
    "Audio only",
    "Combined"
])

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        FIGURES /
        f"Figure_49A_Four_Condition_Accuracy.{extension}",
        bbox_inches="tight"
    )

plt.close(fig)

# Category-level figure.
for model_name in models:

    data = category_metrics[
        category_metrics["model"] == model_name
    ]

    pivot = data.pivot(
        index="category",
        columns="condition",
        values="category_accuracy"
    ).reindex(
        index=list(expected_categories),
        columns=conditions
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(4)
    width = 0.2

    for j, condition in enumerate(conditions):

        values = 100 * pivot[condition].to_numpy()

        ax.bar(
            x + (j - 1.5) * width,
            values,
            width,
            label=condition.replace("_", " ")
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(expected_categories))
    ax.set_ylabel("Category accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FIGURES /
            f"Figure_49B_{model_name}_Category_Robustness.{extension}",
            bbox_inches="tight"
        )

    plt.close(fig)

# =============================================================================
# 15. SAVE FINAL AUDIT
# =============================================================================

audit = {
    "experiment": "Isolated audiovisual encoding ablation",
    "dataset": "FakeAVCeleb v1.2",
    "selected_test_videos": 48,
    "conditions": conditions,
    "models": list(models),
    "frozen_thresholds": THRESHOLDS,
    "original_notebook": str(NOTEBOOK),
    "original_notebook_sha256": NOTEBOOK_HASH,
    "original_source_code_cell_index": SOURCE_INDEX,
    "checkpoints": checkpoint_info,
    "video_only": (
        "H264 CRF18 video; original compressed audio packets copied"
    ),
    "audio_only": (
        "Original compressed video packets copied; "
        "AAC 16kHz mono audio"
    ),
    "combined": (
        "H264 CRF18 video and AAC 16kHz mono audio "
        "from Cell 48"
    ),
    "video_level_predictions": len(all_predictions),
    "new_window_predictions": len(window_df),
    "copied_stream_payloads_verified": True,
    "window_duration_sec": WINDOW_SEC,
    "windows_per_video": 5,
    "aggregation": "mean of five window sigmoid probabilities",
    "training_performed": False,
    "dataset_download_performed": False,
    "limitations": [
        "Balanced controlled subset of 48 test videos",
        "Not an independent external validation dataset",
        "Remuxing may change timestamps and container behavior",
        "No separate control for container-only remuxing",
        "Audio-only transcoding can alter synchronization timing",
        "Bootstrap resampling is at video level, not identity level",
        "Original predictions still require comparison with "
        "the previously frozen full-test prediction archive"
    ],
    "created_utc": datetime.now(timezone.utc).isoformat()
}

AUDIT_FILE = LOGS / "Cell49_Final_Experiment_Audit.json"

AUDIT_FILE.write_text(
    json.dumps(audit, indent=2, default=str)
)

# =============================================================================
# 16. FINAL REPORT
# =============================================================================

print("\n" + "=" * 90)
print("CELL 49 — EXPERIMENT COMPLETED")
print("=" * 90)

print("\nFOUR-CONDITION PERFORMANCE (FROZEN THRESHOLDS)")
print(
    frozen[
        [
            "model", "condition", "accuracy",
            "balanced_accuracy", "macro_f1",
            "TN", "FP", "FN", "TP"
        ]
    ].to_string(index=False)
)

print("\nCATEGORY-SPECIFIC PERFORMANCE")
print(
    category_metrics[
        [
            "model", "condition", "category",
            "correct", "n", "category_accuracy"
        ]
    ].to_string(index=False)
)

print("\nPAIRED STATISTICAL TESTS")
print(
    stats[
        [
            "model", "comparison", "accuracy_difference",
            "bootstrap_95ci_lower", "bootstrap_95ci_upper",
            "exact_mcnemar_p", "holm_adjusted_p"
        ]
    ].to_string(index=False)
)

print("\nPREDICTION STABILITY")
print(stability.to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nAUDIT:")
print(AUDIT_FILE)

print("\nNo retraining or dataset downloading performed.")
print("=" * 90)