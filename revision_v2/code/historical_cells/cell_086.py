# =============================================================================
# CELL 50 — CONTAINER-ONLY CONTROL + ORIGINAL-INFERENCE CONSISTENCY AUDIT
# SMD-Net V2 | Scientific Reports
#
# A. Remux 48 originals to MKV, copying BOTH compressed streams unchanged.
# B. Verify video AND audio packet payloads were preserved.
# C. Evaluate remuxed videos using exact Cell 48/49 inference implementation.
# D. Compare original Cell 48 probabilities against frozen full-test predictions.
# E. Compare Original, Remux, Video-only, Audio-only, Combined.
# F. Save publication tables, figures, audit and resumable predictions.
#
# NO RETRAINING | NO DATASET DOWNLOAD | NO THRESHOLD RETUNING
# =============================================================================

import os, sys, ast, json, time, shutil, hashlib, subprocess, warnings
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

warnings.filterwarnings("ignore", category=FutureWarning)

print("=" * 88)
print("CELL 50 — CONTAINER CONTROL AND INFERENCE CONSISTENCY")
print("=" * 88)

# =============================================================================
# 1. DRIVE, GPU, PATHS
# =============================================================================

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/SMDNet_V2_ScientificReports")
EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"
RESULTS = EXP / "Results"
CELL49 = RESULTS / "Cell49_Isolated_Encoding"

OUT = RESULTS / "Cell50_Container_Control"
MEDIA_DIR = EXP / "Container_Only_Remux"
TABLES = OUT / "Tables"
FIGURES = OUT / "Figures"

for directory in [LOGS, OUT, MEDIA_DIR, TABLES, FIGURES]:
    directory.mkdir(parents=True, exist_ok=True)

if not ROOT.is_dir():
    raise FileNotFoundError(f"Project folder not accessible: {ROOT}")

if not torch.cuda.is_available():
    raise RuntimeError("Enable a T4 GPU before running Cell 50.")

DEVICE = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))

MANIFEST_PATH = LOGS / "Cell45_Processing_Manifest.csv"
CELL48_PRED_PATH = RESULTS / "Cell48_Paired_Video_Predictions.csv"
CELL48_SIGNATURE_PATH = LOGS / "Cell48_Run_Signature.json"
CELL49_PRED_PATH = CELL49 / "Cell49_All_Four_Condition_Predictions.csv"

FROZEN_FILES = {
    "Full_SSL": ROOT / "05_Predictions" /
        "smdnet_v2_final_test_5window_predictions.csv",
    "NoSSL": ROOT / "05_Predictions" /
        "smdnet_v2_nossl_test_5window_predictions.csv"
}

for path in [
    MANIFEST_PATH, CELL48_PRED_PATH,
    CELL48_SIGNATURE_PATH, CELL49_PRED_PATH
]:
    if not path.is_file():
        raise FileNotFoundError(path)

manifest = pd.read_csv(MANIFEST_PATH)
cell48 = pd.read_csv(CELL48_PRED_PATH)
cell49 = pd.read_csv(CELL49_PRED_PATH)

assert len(manifest) == 48
assert len(cell48) == 96
assert len(cell49) == 192
assert manifest["relative_path"].is_unique

assert manifest["category"].value_counts().to_dict() == {
    "RVRA": 12, "RVFA": 12, "FVRA": 12, "FVFA": 12
}

THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

FRACTIONS = np.array([0., 0.25, 0.5, 0.75, 1.], dtype=np.float64)
WINDOW_SEC = 0.8

# =============================================================================
# 2. UTILITY FUNCTIONS
# =============================================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def command_output(args):
    p = subprocess.run(
        args, capture_output=True, text=True
    )
    if p.returncode:
        raise RuntimeError(
            "Command failed: " + " ".join(map(str, args))
            + "\n" + p.stderr[-2500:]
        )
    return p.stdout

def probe(path):
    return json.loads(command_output([
        "ffprobe", "-v", "error",
        "-show_streams", "-show_format",
        "-of", "json", str(path)
    ]))

def stream(info, kind):
    result = [
        x for x in info["streams"]
        if x.get("codec_type") == kind
    ]
    if len(result) != 1:
        raise RuntimeError(
            f"Expected one {kind} stream; found {len(result)}"
        )
    return result[0]

def duration(path):
    value = float(probe(path)["format"]["duration"])
    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(f"Invalid duration: {path}")
    return value

def safe_relative(value):
    p = Path(str(value).replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe relative path: {value}")
    return p

def packet_fingerprint(path, selector):
    # Compares compressed packet payload hashes, not timestamps.
    info = json.loads(command_output([
        "ffprobe", "-v", "error",
        "-select_streams", selector,
        "-show_packets",
        "-show_entries", "packet=data_hash",
        "-show_data_hash", "sha256",
        "-of", "json", str(path)
    ]))
    hashes = [
        x.get("data_hash")
        for x in info.get("packets", [])
    ]
    if not hashes or any(not x for x in hashes):
        raise RuntimeError(f"Packet hashing failed: {path}")
    digest = hashlib.sha256(
        "\n".join(hashes).encode()
    ).hexdigest()
    return len(hashes), digest

def save_csv_atomic(records, path):
    temporary = Path("/content") / (path.stem + ".tmp.csv")
    pd.DataFrame(records).to_csv(temporary, index=False)
    shutil.copy2(temporary, path)

# =============================================================================
# 3. CHECK ORIGINAL CELL 48 PROVENANCE
# =============================================================================

print("\nSTEP 3 — VERIFYING EXPERIMENT PROVENANCE")

sig48 = json.loads(CELL48_SIGNATURE_PATH.read_text())

assert sig48["manifest_sha256"] == sha256_file(MANIFEST_PATH)
assert sig48["thresholds"] == THRESHOLDS
assert sig48["source_code_cell_index"] == 49

if cell48.duplicated(["relative_path", "encoding"]).any():
    raise RuntimeError("Duplicate Cell 48 predictions.")

if cell49.duplicated(["relative_path", "encoding"]).any():
    raise RuntimeError("Duplicate Cell 49 predictions.")

if set(cell48["relative_path"]) != set(manifest["relative_path"]):
    raise RuntimeError("Cell 48 cohort mismatch.")

if set(cell49["relative_path"]) != set(manifest["relative_path"]):
    raise RuntimeError("Cell 49 cohort mismatch.")

# =============================================================================
# 4. ORIGINAL NOTEBOOK ARCHITECTURE AND PREPROCESSING
# =============================================================================

print("\nSTEP 4 — RESTORING ORIGINAL INFERENCE DEFINITIONS")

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

if sha256_file(NOTEBOOK) != sig48["notebook_sha256"]:
    raise RuntimeError("Notebook differs from Cell 48.")

notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

code_cells = [
    "".join(c.get("source", []))
    for c in notebook["cells"]
    if c.get("cell_type") == "code"
]

SOURCE_INDEX = 49
source = code_cells[SOURCE_INDEX]
tree = ast.parse(source)

REQUIRED = [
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

missing = [name for name in REQUIRED if name not in definitions]

if missing:
    raise RuntimeError(f"Missing notebook definitions: {missing}")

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
    f_min=0.,
    f_max=8000.,
    power=2.,
    center=True
)

ffmpeg_path = shutil.which("ffmpeg")
assert ffmpeg_path is not None

DECODER_STATS = {
    "opencv_success": 0,
    "ffmpeg_fallback": 0,
    "complete_failure": 0
}

# Execute only explicitly selected definitions from your trusted notebook.
for name in REQUIRED:
    module = ast.Module(
        body=[definitions[name]],
        type_ignores=[]
    )
    ast.fix_missing_locations(module)
    exec(
        compile(
            module,
            f"{NOTEBOOK.name}:original_cell49:{name}",
            "exec"
        ),
        globals()
    )

print("Original architecture and decoders: recovered")

# =============================================================================
# 5. LOAD FROZEN CHECKPOINTS
# =============================================================================

print("\nSTEP 5 — LOADING FROZEN CHECKPOINTS")

CHECKPOINTS = {
    "Full_SSL": ROOT / "04_Checkpoints" /
        "Full_SSL_Initialized_Fast/smdnet_v2_full_best.pt",
    "NoSSL": ROOT / "04_Checkpoints" /
        "NoSSL_Fast/smdnet_v2_nossl_best.pt"
}

models = {}

for name, path in CHECKPOINTS.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    if sha256_file(path) != sig48["checkpoint_sha256"][name]:
        raise RuntimeError(f"Checkpoint changed: {name}")

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True
    )

    if checkpoint.get("test_data_used") is not False:
        raise RuntimeError(f"Checkpoint provenance mismatch: {name}")

    if name == "NoSSL" and checkpoint.get("stageA_loaded") is not False:
        raise RuntimeError("NoSSL provenance mismatch.")

    model = SMDNetV2(pretrained_visual=False)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    models[name] = model.to(DEVICE).eval()

    print(
        f"{name}: strict checkpoint loading PASS "
        f"(epoch {checkpoint.get('epoch')})"
    )

# =============================================================================
# 6. CREATE CONTAINER-ONLY REMUXES AND VERIFY BOTH STREAMS
# =============================================================================

print("\nSTEP 6 — CREATING CONTAINER-ONLY CONTROLS")

MEDIA_MANIFEST = LOGS / "Cell50_Remux_Integrity_Manifest.csv"
media_rows = []

for i, row in manifest.iterrows():

    rel = safe_relative(row["relative_path"])
    original = Path(str(row["original_path"]))
    target = MEDIA_DIR / rel.with_suffix(".mkv")

    if not original.is_file():
        raise FileNotFoundError(original)

    if sha256_file(original).lower() != str(
        row["expected_sha256"]
    ).lower():
        raise RuntimeError(f"Original SHA256 mismatch: {rel}")

    target.parent.mkdir(parents=True, exist_ok=True)

    if not target.exists() or target.stat().st_size == 0:

        temp = target.with_name(
            target.stem + ".temporary.mkv"
        )

        if temp.exists():
            temp.unlink()

        command_output([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-y", "-i", str(original),
            "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-map_metadata", "-1",
            str(temp)
        ])

        temp.replace(target)

    original_info = probe(original)
    target_info = probe(target)

    ov = stream(original_info, "video")
    oa = stream(original_info, "audio")
    tv = stream(target_info, "video")
    ta = stream(target_info, "audio")

    video_codec_same = (
        ov.get("codec_name") == tv.get("codec_name")
    )
    audio_codec_same = (
        oa.get("codec_name") == ta.get("codec_name")
    )

    video_packets_same = (
        packet_fingerprint(original, "v:0")
        == packet_fingerprint(target, "v:0")
    )

    audio_packets_same = (
        packet_fingerprint(original, "a:0")
        == packet_fingerprint(target, "a:0")
    )

    passed = all([
        video_codec_same,
        audio_codec_same,
        video_packets_same,
        audio_packets_same
    ])

    record = {
        "relative_path": rel.as_posix(),
        "category": str(row["category"]),
        "original_path": str(original),
        "remux_path": str(target),
        "remux_sha256": sha256_file(target),
        "original_video_codec": ov.get("codec_name"),
        "remux_video_codec": tv.get("codec_name"),
        "original_audio_codec": oa.get("codec_name"),
        "remux_audio_codec": ta.get("codec_name"),
        "video_packet_payloads_preserved": video_packets_same,
        "audio_packet_payloads_preserved": audio_packets_same,
        "passed": passed
    }

    media_rows.append(record)

    save_csv_atomic(media_rows, MEDIA_MANIFEST)

    if not passed:
        raise RuntimeError(
            f"Container-only integrity check FAILED: {rel}"
        )

    print(
        f"[{i+1:02d}/48] Remux integrity PASS",
        flush=True
    )

print("\nAll 48 remuxed videos passed both-stream integrity checks.")

# =============================================================================
# 7. ORIGINAL-INFERENCE CONSISTENCY AGAINST FROZEN TEST
# =============================================================================

print("\nSTEP 7 — COMPARING ORIGINAL PREDICTIONS WITH FROZEN TEST")

CONSISTENCY_PATH = TABLES / "Table_50A_Inference_Consistency.csv"
consistency_rows = []
missing_frozen = []

for name, frozen_path in FROZEN_FILES.items():

    if not frozen_path.is_file():
        missing_frozen.append(name)
        continue

    frozen = pd.read_csv(frozen_path)

    probability_col = (
        "probability_manipulated"
        if name == "Full_SSL"
        else "nossl_probability"
    )

    if "relative_path" not in frozen.columns:
        raise RuntimeError(
            f"Frozen {name} file has no relative_path column."
        )

    if probability_col not in frozen.columns:
        raise RuntimeError(
            f"Frozen {name} file lacks {probability_col}."
        )

    if frozen["relative_path"].duplicated().any():
        raise RuntimeError(
            f"Duplicate frozen prediction paths: {name}"
        )

    original48 = cell48[
        cell48["encoding"] == "Original"
    ][
        ["relative_path", f"{name}_probability"]
    ].copy()

    joined = original48.merge(
        frozen[["relative_path", probability_col]],
        on="relative_path",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if not joined["_merge"].eq("both").all():
        missing = joined.loc[
            joined["_merge"] != "both", "relative_path"
        ].tolist()
        raise RuntimeError(
            f"{name}: {len(missing)} frozen predictions missing. "
            f"Examples: {missing[:3]}"
        )

    joined["absolute_difference"] = (
        joined[f"{name}_probability"]
        - joined[probability_col]
    ).abs()

    joined["model"] = name

    consistency_rows.extend(
        joined[
            [
                "model",
                "relative_path",
                f"{name}_probability",
                probability_col,
                "absolute_difference"
            ]
        ].rename(
            columns={
                f"{name}_probability": "cell48_probability",
                probability_col: "frozen_test_probability"
            }
        ).to_dict("records")
    )

if consistency_rows:

    consistency_df = pd.DataFrame(consistency_rows)
    consistency_df.to_csv(CONSISTENCY_PATH, index=False)

    print("\nOriginal inference consistency:")

    for name in consistency_df["model"].unique():

        sub = consistency_df[
            consistency_df["model"] == name
        ]

        print(
            f"{name}: n={len(sub)}, "
            f"mean |delta|={sub['absolute_difference'].mean():.8f}, "
            f"max |delta|={sub['absolute_difference'].max():.8f}"
        )

else:
    consistency_df = pd.DataFrame()
    print("Frozen prediction files unavailable.")

if missing_frozen:
    print(
        "Missing frozen files for:",
        ", ".join(missing_frozen)
    )
    print(
        "Consistency audit will be marked INCOMPLETE, "
        "not silently passed."
    )

CONSISTENCY_TOLERANCE = 1e-4

consistency_status = {}

for name in models:

    sub = (
        consistency_df[consistency_df["model"] == name]
        if not consistency_df.empty
        else pd.DataFrame()
    )

    if len(sub) != 48:
        consistency_status[name] = "INCOMPLETE"
    elif sub["absolute_difference"].max() <= CONSISTENCY_TOLERANCE:
        consistency_status[name] = "PASS"
    else:
        consistency_status[name] = "REQUIRES_INVESTIGATION"

print("Consistency status:", consistency_status)

# =============================================================================
# 8. RESUMABLE REMUX INFERENCE
# =============================================================================

print("\nSTEP 8 — RUNNING CONTAINER-ONLY INFERENCE")

PRED_FILE = OUT / "Cell50_Remux_Video_Predictions.csv"
WINDOW_FILE = OUT / "Cell50_Remux_Window_Predictions.csv"
SIGNATURE_FILE = LOGS / "Cell50_Run_Signature.json"

stable_media = pd.DataFrame(media_rows).sort_values(
    "relative_path"
).reset_index(drop=True)

signature = {
    "cell48_signature_sha256": sha256_file(
        CELL48_SIGNATURE_PATH
    ),
    "cell48_predictions_sha256": sha256_file(
        CELL48_PRED_PATH
    ),
    "cell49_predictions_sha256": sha256_file(
        CELL49_PRED_PATH
    ),
    "media_manifest_sha256": hashlib.sha256(
        stable_media.to_csv(index=False).encode()
    ).hexdigest(),
    "notebook_sha256": sha256_file(NOTEBOOK),
    "checkpoints_sha256": {
        name: sha256_file(path)
        for name, path in CHECKPOINTS.items()
    },
    "window_seconds": WINDOW_SEC,
    "fractions": FRACTIONS.tolist(),
    "thresholds": THRESHOLDS
}

if SIGNATURE_FILE.exists():

    previous_signature = json.loads(
        SIGNATURE_FILE.read_text()
    )

    if previous_signature != signature:
        raise RuntimeError(
            "Cell 50 run signature changed. "
            "Do not mix predictions from different protocols."
        )

else:

    if PRED_FILE.exists() or WINDOW_FILE.exists():
        raise RuntimeError(
            "Cell 50 predictions exist without a run signature."
        )

    SIGNATURE_FILE.write_text(
        json.dumps(signature, indent=2)
    )

predictions = (
    pd.read_csv(PRED_FILE).to_dict("records")
    if PRED_FILE.exists()
    else []
)

window_predictions = (
    pd.read_csv(WINDOW_FILE).to_dict("records")
    if WINDOW_FILE.exists()
    else []
)

done = {
    str(record["relative_path"])
    for record in predictions
}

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
            ).unsqueeze(0).to(DEVICE)

            audio = decode_audio_segment(
                path, float(start)
            ).unsqueeze(0).to(DEVICE)

            for name, model in models.items():

                output = model(visual, audio)

                prob = float(
                    torch.sigmoid(
                        output["logit"]
                    ).detach().cpu().reshape(-1)[0]
                )

                if not np.isfinite(prob):
                    raise RuntimeError(
                        f"Nonfinite probability: {path}, {name}"
                    )

                scores[name].append(prob)

                windows.append({
                    "model": name,
                    "window_id": window_id,
                    "start_sec": float(start),
                    "probability": prob
                })

            del visual, audio

    return scores, windows

start_time = time.time()

for i, row in manifest.iterrows():

    rel = safe_relative(row["relative_path"])
    key = rel.as_posix()

    if key in done:
        print(
            f"[{i+1:02d}/48] Already completed",
            flush=True
        )
        continue

    original = Path(str(row["original_path"]))
    remux = MEDIA_DIR / rel.with_suffix(".mkv")

    original_duration = duration(original)

    starts = FRACTIONS * max(
        0., original_duration - WINDOW_SEC
    )

    scores, windows = infer_video(remux, starts)

    record = {
        "relative_path": key,
        "category": str(row["category"]),
        "binary_label": (
            0 if row["category"] == "RVRA" else 1
        ),
        "encoding": "Container_Only",
        "original_duration_sec": original_duration
    }

    for name in models:

        probability = float(np.mean(scores[name]))

        record[f"{name}_probability"] = probability

        record[f"{name}_prediction_frozen"] = int(
            probability >= THRESHOLDS[name]
        )

    predictions.append(record)

    for item in windows:
        window_predictions.append({
            "relative_path": key,
            "category": str(row["category"]),
            "encoding": "Container_Only",
            **item
        })

    save_csv_atomic(predictions, PRED_FILE)
    save_csv_atomic(window_predictions, WINDOW_FILE)

    done.add(key)

    print(
        f"[{i+1:02d}/48] Container-only | "
        f"Full SSL={record['Full_SSL_probability']:.6f} | "
        f"NoSSL={record['NoSSL_probability']:.6f}",
        flush=True
    )

print(
    "\nInference time (minutes):",
    round((time.time() - start_time) / 60, 2)
)

remux_pred = pd.read_csv(PRED_FILE)
remux_windows = pd.read_csv(WINDOW_FILE)

assert len(remux_pred) == 48
assert len(remux_windows) == 480
assert remux_pred["relative_path"].is_unique

# =============================================================================
# 9. FIVE-CONDITION PERFORMANCE
# =============================================================================

print("\nSTEP 9 — FIVE-CONDITION PERFORMANCE")

combined = pd.concat(
    [
        cell49,
        remux_pred
    ],
    ignore_index=True
)

CONDITIONS = [
    "Original",
    "Container_Only",
    "Video_Only",
    "Audio_Only",
    "Combined"
]

assert len(combined) == 240

for relative, group in combined.groupby("relative_path"):
    if set(group["encoding"]) != set(CONDITIONS):
        raise RuntimeError(
            f"Incomplete conditions: {relative}"
        )

combined.to_csv(
    OUT / "Cell50_All_Five_Condition_Predictions.csv",
    index=False
)

metric_rows = []
category_rows = []

for name in models:

    for condition in CONDITIONS:

        sub = combined[
            combined["encoding"] == condition
        ]

        y = sub["binary_label"].astype(int).to_numpy()

        probs = sub[
            f"{name}_probability"
        ].to_numpy()

        predictions_binary = (
            probs >= THRESHOLDS[name]
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, predictions_binary, labels=[0, 1]
        ).ravel()

        metric_rows.append({
            "model": name,
            "condition": condition,
            "n": len(sub),
            "accuracy": accuracy_score(
                y, predictions_binary
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y, predictions_binary
            ),
            "macro_f1": f1_score(
                y, predictions_binary,
                average="macro",
                zero_division=0
            ),
            "roc_auc": roc_auc_score(y, probs),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        })

        for category in ["RVRA", "RVFA", "FVRA", "FVFA"]:

            cat = sub[sub["category"] == category]

            yc = cat["binary_label"].astype(int).to_numpy()
            pc = (
                cat[f"{name}_probability"].to_numpy()
                >= THRESHOLDS[name]
            ).astype(int)

            category_rows.append({
                "model": name,
                "condition": condition,
                "category": category,
                "n": len(cat),
                "correct": int((pc == yc).sum()),
                "category_accuracy": float((pc == yc).mean())
            })

metrics = pd.DataFrame(metric_rows)
categories = pd.DataFrame(category_rows)

metrics.to_csv(
    TABLES / "Table_50B_Five_Condition_Performance.csv",
    index=False
)

categories.to_csv(
    TABLES / "Table_50C_Category_Performance.csv",
    index=False
)

# =============================================================================
# 10. PAIRED REMUX STATISTICS
# =============================================================================

print("\nSTEP 10 — PAIRED CONTAINER-ONLY STATISTICS")

stat_rows = []
rng = np.random.default_rng(20261010)

for name in models:

    wide = combined.pivot(
        index="relative_path",
        columns="encoding",
        values=f"{name}_probability"
    )

    labels = (
        combined.drop_duplicates("relative_path")
        .set_index("relative_path")["binary_label"]
    )

    wide = wide.join(labels)

    y = wide["binary_label"].astype(int).to_numpy()

    original_prob = wide["Original"].to_numpy()
    remux_prob = wide["Container_Only"].to_numpy()

    original_pred = (
        original_prob >= THRESHOLDS[name]
    ).astype(int)

    remux_pred_binary = (
        remux_prob >= THRESHOLDS[name]
    ).astype(int)

    original_correct = (original_pred == y).astype(int)
    remux_correct = (remux_pred_binary == y).astype(int)

    b = int(
        ((original_correct == 1) & (remux_correct == 0)).sum()
    )
    c = int(
        ((original_correct == 0) & (remux_correct == 1)).sum()
    )

    discordant = b + c

    p = (
        float(binomtest(min(b, c), discordant, 0.5).pvalue)
        if discordant else 1.0
    )

    bootstrap = []

    for _ in range(5000):
        idx = rng.integers(0, len(y), len(y))
        bootstrap.append(
            remux_correct[idx].mean()
            - original_correct[idx].mean()
        )

    ci_low, ci_high = np.quantile(
        bootstrap, [0.025, 0.975]
    )

    delta = remux_prob - original_prob

    stat_rows.append({
        "model": name,
        "n_pairs": len(y),
        "original_accuracy": float(original_correct.mean()),
        "container_accuracy": float(remux_correct.mean()),
        "accuracy_difference": float(
            remux_correct.mean() - original_correct.mean()
        ),
        "bootstrap_95ci_lower": float(ci_low),
        "bootstrap_95ci_upper": float(ci_high),
        "original_correct_container_wrong": b,
        "original_wrong_container_correct": c,
        "exact_mcnemar_p": p,
        "prediction_flips": int(
            (original_pred != remux_pred_binary).sum()
        ),
        "mean_probability_change": float(delta.mean()),
        "mean_absolute_probability_change": float(
            np.abs(delta).mean()
        ),
        "max_absolute_probability_change": float(
            np.abs(delta).max()
        )
    })

stats = pd.DataFrame(stat_rows)

stats.to_csv(
    TABLES / "Table_50D_Container_Control_Paired_Tests.csv",
    index=False
)

# =============================================================================
# 11. PUBLICATION FIGURES
# =============================================================================

print("\nSTEP 11 — CREATING FIGURES")

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 140,
    "savefig.dpi": 300
})

fig, ax = plt.subplots(figsize=(10, 5.5))

x = np.arange(len(CONDITIONS))
width = 0.34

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
        x + offset, values, width,
        label=name.replace("_", " ")
    )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8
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
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        FIGURES / f"Figure_50A_Five_Condition_Accuracy.{ext}",
        bbox_inches="tight"
    )

plt.close(fig)

for name in models:

    wide = combined.pivot(
        index="relative_path",
        columns="encoding",
        values=f"{name}_probability"
    )

    category_lookup = (
        combined.drop_duplicates("relative_path")
        .set_index("relative_path")["category"]
    )

    wide = wide.join(category_lookup)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    for category in ["RVRA", "RVFA", "FVRA", "FVFA"]:

        sub = wide[wide["category"] == category]

        ax.scatter(
            sub["Original"],
            sub["Container_Only"],
            label=category,
            s=45,
            alpha=0.8
        )

    ax.plot(
        [0, 1], [0, 1],
        "--", color="gray", linewidth=1
    )

    ax.axvline(
        THRESHOLDS[name],
        linestyle=":", color="black"
    )
    ax.axhline(
        THRESHOLDS[name],
        linestyle=":", color="black"
    )

    ax.set(
        xlabel="Original manipulation probability",
        ylabel="Container-only manipulation probability",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02)
    )

    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=9)
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(
            FIGURES /
            f"Figure_50B_{name}_Container_Probability_Stability.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

# =============================================================================
# 12. FINAL AUDIT
# =============================================================================

all_integrity_passed = bool(
    pd.DataFrame(media_rows)["passed"].all()
)

audit = {
    "experiment": (
        "Container-only remuxing control and original "
        "inference consistency audit"
    ),
    "dataset": "FakeAVCeleb v1.2",
    "cohort": 48,
    "categories": {
        "RVRA": 12, "RVFA": 12,
        "FVRA": 12, "FVFA": 12
    },
    "conditions": CONDITIONS,
    "models": list(models),
    "thresholds": THRESHOLDS,
    "original_notebook": str(NOTEBOOK),
    "notebook_sha256": sha256_file(NOTEBOOK),
    "architecture_cell_index": SOURCE_INDEX,
    "container_only_transformation": (
        "Matroska remux, -c:v copy -c:a copy, "
        "compressed packet payloads verified"
    ),
    "both_streams_preserved": all_integrity_passed,
    "consistency_tolerance_absolute_probability":
        CONSISTENCY_TOLERANCE,
    "frozen_prediction_consistency": consistency_status,
    "original_test_prediction_files": {
        name: str(path)
        for name, path in FROZEN_FILES.items()
    },
    "video_condition_records": len(combined),
    "remux_window_predictions": len(remux_windows),
    "training_performed": False,
    "dataset_download_performed": False,
    "limitations": [
        "Small balanced subset of 48 videos",
        "Not an independent external validation",
        "Container remux may alter timestamps or seeking behavior",
        "Packet payload integrity does not prove identical decoded frames",
        "Video-level bootstrap does not account for identity clustering",
        "Encoding conditions may interact nonadditively"
    ],
    "created_utc": datetime.now(timezone.utc).isoformat()
}

AUDIT_PATH = LOGS / "Cell50_Final_Experiment_Audit.json"

AUDIT_PATH.write_text(
    json.dumps(audit, indent=2, default=str)
)

# =============================================================================
# 13. FINAL REPORT
# =============================================================================

print("\n" + "=" * 88)
print("CELL 50 — COMPLETED")
print("=" * 88)

print("\nORIGINAL-INFERENCE CONSISTENCY")
for name, status in consistency_status.items():
    print(name, ":", status)

print("\nFIVE-CONDITION PERFORMANCE")
print(
    metrics[
        [
            "model", "condition", "accuracy",
            "balanced_accuracy", "macro_f1",
            "TN", "FP", "FN", "TP"
        ]
    ].to_string(index=False)
)

print("\nCONTAINER-ONLY PAIRED STATISTICS")
print(stats.to_string(index=False))

print("\nCATEGORY-SPECIFIC PERFORMANCE")
print(
    categories[
        [
            "model", "condition", "category",
            "correct", "n", "category_accuracy"
        ]
    ].to_string(index=False)
)

print("\nPACKET INTEGRITY:", "PASS" if all_integrity_passed else "FAIL")
print("Training performed: NO")
print("Dataset downloaded: NO")
print("\nResults:", OUT)
print("Tables:", TABLES)
print("Figures:", FIGURES)
print("Audit:", AUDIT_PATH)
print("=" * 88)