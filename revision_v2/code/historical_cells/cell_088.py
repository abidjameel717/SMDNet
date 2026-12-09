# =============================================================================
# CELL 52 — ORIGINAL MIXED-PRECISION INFERENCE REPRODUCIBILITY
# SMD-Net V2 | Scientific Reports
#
# Full SSL: 5 windows in ONE batch + CUDA AMP (original Cell 40)
# NoSSL:    5 separate window forwards + CUDA AMP (original Cell 54)
#
# Compares:
#   A. Frozen full-test predictions
#   B. Cell 48 original predictions (full precision)
#   C. Cell 52 original-protocol predictions (mixed precision)
#
# 48 videos, 2 models, 480 window predictions
# No training, no dataset download, no media conversion
# Resumable; existing results remain untouched
# =============================================================================

import ast, json, hashlib, shutil, subprocess, time
from pathlib import Path
from datetime import datetime, timezone
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import cv2
import matplotlib.pyplot as plt

from torchvision.models import resnet18, ResNet18_Weights
from google.colab import drive

print("=" * 88)
print("CELL 52 — MIXED-PRECISION REPRODUCIBILITY VERIFICATION")
print("=" * 88)

# ---------------------------------------------------------------------------
# 1. PROJECT AND GPU
# ---------------------------------------------------------------------------

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/SMDNet_V2_ScientificReports")
EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"
RESULTS = EXP / "Results"

OUT = RESULTS / "Cell52_Mixed_Precision_Verification"
TABLES = OUT / "Tables"
FIGURES = OUT / "Figures"

for p in [OUT, TABLES, FIGURES, LOGS]:
    p.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("Enable a T4 GPU runtime.")

DEVICE = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))

MANIFEST = LOGS / "Cell45_Processing_Manifest.csv"
CELL48 = RESULTS / "Cell48_Paired_Video_Predictions.csv"
SIG48 = LOGS / "Cell48_Run_Signature.json"

FROZEN = {
    "Full_SSL": (
        ROOT / "05_Predictions" /
        "smdnet_v2_final_test_5window_predictions.csv",
        "probability_manipulated"
    ),
    "NoSSL": (
        ROOT / "05_Predictions" /
        "smdnet_v2_nossl_test_5window_predictions.csv",
        "nossl_probability"
    )
}

CHECKPOINTS = {
    "Full_SSL": (
        ROOT / "04_Checkpoints/Full_SSL_Initialized_Fast/"
        "smdnet_v2_full_best.pt"
    ),
    "NoSSL": (
        ROOT / "04_Checkpoints/NoSSL_Fast/"
        "smdnet_v2_nossl_best.pt"
    )
}

THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_key(s):
    return str(s).replace("\\", "/").lstrip("./")

for p in [MANIFEST, CELL48, SIG48]:
    if not p.is_file():
        raise FileNotFoundError(p)

manifest = pd.read_csv(MANIFEST)
previous = pd.read_csv(CELL48)
sig48 = json.loads(SIG48.read_text())

if len(manifest) != 48:
    raise RuntimeError("Expected 48 selected videos.")

if manifest["relative_path"].duplicated().any():
    raise RuntimeError("Duplicate cohort identifiers.")

if manifest["category"].value_counts().to_dict() != {
    "RVRA": 12, "RVFA": 12,
    "FVRA": 12, "FVFA": 12
}:
    raise RuntimeError("Unexpected category distribution.")

if sig48["manifest_sha256"] != sha256_file(MANIFEST):
    raise RuntimeError("Manifest changed since Cell 48.")

if sig48["thresholds"] != THRESHOLDS:
    raise RuntimeError("Frozen thresholds changed.")

original48 = previous[
    previous["encoding"] == "Original"
].copy()

if len(original48) != 48:
    raise RuntimeError("Cell 48 original cohort incomplete.")

# ---------------------------------------------------------------------------
# 2. ORIGINAL NOTEBOOK DEFINITIONS
# ---------------------------------------------------------------------------

print("\n[2] Recovering original model and decoder definitions")

notebooks = sorted(
    ROOT.rglob("Video_forgery*.ipynb"),
    key=lambda p: (
        p.name != "Video_forgery (1).ipynb",
        -p.stat().st_size
    )
)

if not notebooks:
    raise FileNotFoundError("Original notebook unavailable.")

NOTEBOOK = notebooks[0]

if sha256_file(NOTEBOOK) != sig48["notebook_sha256"]:
    raise RuntimeError("Original notebook hash changed.")

nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

cells = [
    "".join(c.get("source", []))
    for c in nb["cells"]
    if c.get("cell_type") == "code"
]

if len(cells) <= 54:
    raise RuntimeError("Notebook missing evaluation cells.")

# Verify the original evaluation protocols from their actual source.
full_eval = cells[40]
nossl_eval = cells[54]

if "torch.amp.autocast" not in full_eval:
    raise RuntimeError("Full SSL original AMP protocol not found.")

if "torch.amp.autocast" not in nossl_eval:
    raise RuntimeError("NoSSL original AMP protocol not found.")

if "torch.stack" not in full_eval:
    raise RuntimeError("Full SSL five-window batching not found.")

print("Original Full SSL: CUDA AMP, five-window batch")
print("Original NoSSL: CUDA AMP, per-window inference")

SOURCE_INDEX = sig48["source_code_cell_index"]

if SOURCE_INDEX != 49:
    raise RuntimeError("Unexpected original model source index.")

tree = ast.parse(cells[SOURCE_INDEX])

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
    n.name: n
    for n in tree.body
    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
}

missing = [n for n in required if n not in definitions]

if missing:
    raise RuntimeError(f"Missing original definitions: {missing}")

# Original preprocessing constants.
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
    raise RuntimeError("FFmpeg not available.")

DECODER_STATS = {
    "opencv_success": 0,
    "ffmpeg_fallback": 0,
    "complete_failure": 0
}

# Execute only the known definitions from the user's original notebook.
for name in required:
    module = ast.Module(
        body=[definitions[name]],
        type_ignores=[]
    )
    ast.fix_missing_locations(module)
    exec(
        compile(module, f"original:{name}", "exec"),
        globals()
    )

print("Model and decoder definitions restored.")

# ---------------------------------------------------------------------------
# 3. FROZEN REFERENCE DATA
# ---------------------------------------------------------------------------

print("\n[3] Loading frozen full-test reference predictions")

references = {}

for name, (path, probability_col) in FROZEN.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    for col in ["relative_path", probability_col]:
        if col not in df.columns:
            raise RuntimeError(
                f"{name} missing frozen column: {col}"
            )

    df["join_key"] = df["relative_path"].map(normalize_key)

    if df["join_key"].duplicated().any():
        raise RuntimeError(f"Duplicate frozen keys: {name}")

    references[name] = (
        df.set_index("join_key")[probability_col]
        .astype(float)
        .to_dict()
    )

    print(name, "| frozen rows:", len(df))

# ---------------------------------------------------------------------------
# 4. CHECKPOINTS
# ---------------------------------------------------------------------------

print("\n[4] Loading unchanged model checkpoints")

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
        raise RuntimeError("NoSSL checkpoint provenance mismatch.")

    model = SMDNetV2(pretrained_visual=False)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    models[name] = model.to(DEVICE).eval()

    print(name, "| strict loading PASS")

# ---------------------------------------------------------------------------
# 5. MEDIA DURATION AND WINDOW STARTS
# ---------------------------------------------------------------------------

print("\n[5] Preparing original five-window protocol")

FRACTIONS = np.array(
    [0.0, 0.25, 0.5, 0.75, 1.0],
    dtype=np.float64
)

def get_media_duration(path):
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path)
        ],
        capture_output=True,
        text=True
    )

    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed: {path}\n{proc.stderr[-1000:]}"
        )

    value = float(proc.stdout.strip())

    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(f"Invalid duration: {path}")

    return value

def five_starts(duration):
    return FRACTIONS * max(
        0.0, float(duration) - WINDOW_SEC
    )

# ---------------------------------------------------------------------------
# 6. SIGNATURE AND RESUME
# ---------------------------------------------------------------------------

PRED_PATH = OUT / "Cell52_Mixed_Precision_Video_Predictions.csv"
WINDOW_PATH = OUT / "Cell52_Mixed_Precision_Window_Predictions.csv"
SIGNATURE_PATH = LOGS / "Cell52_Run_Signature.json"

signature = {
    "manifest_sha256": sha256_file(MANIFEST),
    "cell48_sha256": sha256_file(CELL48),
    "cell48_signature_sha256": sha256_file(SIG48),
    "notebook_sha256": sha256_file(NOTEBOOK),
    "checkpoints": {
        k: sha256_file(v)
        for k, v in CHECKPOINTS.items()
    },
    "frozen_references": {
        k: sha256_file(v[0])
        for k, v in FROZEN.items()
    },
    "thresholds": THRESHOLDS,
    "precision": "torch.amp.autocast(device_type='cuda', enabled=True)",
    "full_ssl_batch": 5,
    "nossl_batch": 1,
    "windows": 5,
    "window_seconds": WINDOW_SEC,
    "window_fractions": FRACTIONS.tolist()
}

if SIGNATURE_PATH.exists():

    old = json.loads(SIGNATURE_PATH.read_text())

    if old != signature:
        raise RuntimeError(
            "Cell 52 run signature changed. "
            "Do not mix results from different protocols."
        )

else:

    if PRED_PATH.exists() or WINDOW_PATH.exists():
        raise RuntimeError(
            "Existing Cell 52 results have no signature."
        )

    SIGNATURE_PATH.write_text(
        json.dumps(signature, indent=2)
    )

records = (
    pd.read_csv(PRED_PATH).to_dict("records")
    if PRED_PATH.exists()
    else []
)

window_records = (
    pd.read_csv(WINDOW_PATH).to_dict("records")
    if WINDOW_PATH.exists()
    else []
)

done = {
    str(r["relative_path"])
    for r in records
}

def save_progress():

    for data, target in [
        (records, PRED_PATH),
        (window_records, WINDOW_PATH)
    ]:

        temp = Path("/content") / (
            target.stem + ".temporary.csv"
        )

        pd.DataFrame(data).to_csv(temp, index=False)
        shutil.copy2(temp, target)

# ---------------------------------------------------------------------------
# 7. EXACT MODEL-SPECIFIC AMP INFERENCE
# ---------------------------------------------------------------------------

print("\n[7] Running mixed-precision original-video inference")

def evaluate_one_video(path, starts):

    visuals = []
    audios = []

    for start in starts:

        v = decode_visual_segment(
            path, float(start),
            WINDOW_SEC, NUM_FRAMES
        )

        a = decode_audio_segment(
            path, float(start),
            WINDOW_SEC
        )

        if tuple(v.shape) != (16, 3, 224, 224):
            raise RuntimeError(
                f"Unexpected visual shape: {tuple(v.shape)}"
            )

        if tuple(a.shape) != (1, 128, 81):
            raise RuntimeError(
                f"Unexpected audio shape: {tuple(a.shape)}"
            )

        visuals.append(v)
        audios.append(a)

    output = {}

    with torch.inference_mode():

        # FULL SSL:
        # Original frozen evaluation uses 5 windows as one batch,
        # with CUDA automatic mixed precision.
        vbatch = torch.stack(visuals, 0).to(DEVICE)
        abatch = torch.stack(audios, 0).to(DEVICE)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=True
        ):
            full_logits = models["Full_SSL"](
                vbatch, abatch
            )["logit"]

        full_probs = (
            torch.sigmoid(full_logits)
            .float()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        if len(full_probs) != 5:
            raise RuntimeError(
                "Full SSL did not return five probabilities."
            )

        del vbatch, abatch

        # NO SSL:
        # Original frozen evaluation uses one window at a time,
        # with CUDA automatic mixed precision.
        nossl_probs = []

        for v, a in zip(visuals, audios):

            v1 = v.unsqueeze(0).to(DEVICE)
            a1 = a.unsqueeze(0).to(DEVICE)

            with torch.amp.autocast(
                "cuda",
                enabled=True
            ):
                logit = models["NoSSL"](
                    v1, a1
                )["logit"]

            prob = float(
                torch.sigmoid(logit)
                .detach()
                .cpu()
                .item()
            )

            nossl_probs.append(prob)

            del v1, a1

    output["Full_SSL"] = np.asarray(
        full_probs, dtype=np.float64
    )

    output["NoSSL"] = np.asarray(
        nossl_probs, dtype=np.float64
    )

    for name, probs in output.items():

        if len(probs) != 5 or not np.isfinite(probs).all():
            raise RuntimeError(
                f"Invalid AMP probabilities: {name}"
            )

    return output

start_time = time.time()

for index, row in manifest.iterrows():

    key = normalize_key(row["relative_path"])

    if key in done:
        print(
            f"[{index+1:02d}/48] Already completed",
            flush=True
        )
        continue

    path = Path(str(row["original_path"]))

    if not path.is_file():
        raise FileNotFoundError(path)

    # Verify original source integrity where manifest checksum exists.
    checksum_columns = [
        "expected_sha256",
        "original_sha256",
        "source_sha256"
    ]

    for col in checksum_columns:
        if col in manifest.columns:
            expected = row[col]

            if pd.notna(expected) and str(expected).strip():
                if sha256_file(path).lower() != str(expected).lower():
                    raise RuntimeError(
                        f"Original checksum mismatch: {key}"
                    )
                break

    duration = get_media_duration(path)
    starts = five_starts(duration)

    probabilities = evaluate_one_video(
        path, starts
    )

    record = {
        "relative_path": key,
        "category": str(row["category"]),
        "binary_label": (
            0 if row["category"] == "RVRA" else 1
        ),
        "duration_sec": duration
    }

    for name in ["Full_SSL", "NoSSL"]:

        video_prob = float(
            np.mean(probabilities[name])
        )

        record[f"{name}_probability"] = video_prob

        record[f"{name}_prediction"] = int(
            video_prob >= THRESHOLDS[name]
        )

        for window_id, (start, prob) in enumerate(
            zip(starts, probabilities[name])
        ):

            window_records.append({
                "relative_path": key,
                "category": str(row["category"]),
                "model": name,
                "window_id": window_id,
                "start_sec": float(start),
                "probability": float(prob)
            })

    records.append(record)
    done.add(key)
    save_progress()

    print(
        f"[{index+1:02d}/48] AMP complete | "
        f"Full SSL={record['Full_SSL_probability']:.8f} | "
        f"NoSSL={record['NoSSL_probability']:.8f}",
        flush=True
    )

print(
    "\nElapsed minutes:",
    round((time.time() - start_time) / 60, 2)
)

amp_predictions = pd.read_csv(PRED_PATH)
amp_windows = pd.read_csv(WINDOW_PATH)

if len(amp_predictions) != 48:
    raise RuntimeError("Expected 48 AMP video predictions.")

if len(amp_windows) != 480:
    raise RuntimeError("Expected 480 AMP window predictions.")

if amp_predictions["relative_path"].duplicated().any():
    raise RuntimeError("Duplicate AMP video predictions.")

# ---------------------------------------------------------------------------
# 8. THREE-WAY COMPARISON
# ---------------------------------------------------------------------------

print("\n[8] Comparing frozen, FP32 and AMP predictions")

comparisons = []
summary_rows = []

original48["join_key"] = original48[
    "relative_path"
].map(normalize_key)

amp_predictions["join_key"] = amp_predictions[
    "relative_path"
].map(normalize_key)

for name in ["Full_SSL", "NoSSL"]:

    fp32 = original48[
        ["join_key", f"{name}_probability"]
    ].rename(
        columns={
            f"{name}_probability": "fp32_probability"
        }
    )

    amp = amp_predictions[
        ["join_key", "category", "binary_label",
         f"{name}_probability"]
    ].rename(
        columns={
            f"{name}_probability": "amp_probability"
        }
    )

    joined = amp.merge(
        fp32,
        on="join_key",
        validate="one_to_one"
    )

    joined["frozen_probability"] = joined[
        "join_key"
    ].map(references[name])

    if joined["frozen_probability"].isna().any():
        raise RuntimeError(
            f"Unmatched frozen predictions: {name}"
        )

    joined["model"] = name

    joined["fp32_absolute_difference"] = (
        joined["fp32_probability"]
        - joined["frozen_probability"]
    ).abs()

    joined["amp_absolute_difference"] = (
        joined["amp_probability"]
        - joined["frozen_probability"]
    ).abs()

    joined["amp_vs_fp32_absolute_difference"] = (
        joined["amp_probability"]
        - joined["fp32_probability"]
    ).abs()

    threshold = THRESHOLDS[name]

    for prefix in ["frozen", "fp32", "amp"]:
        joined[f"{prefix}_prediction"] = (
            joined[f"{prefix}_probability"] >= threshold
        ).astype(int)

    joined["fp32_classification_change"] = (
        joined["fp32_prediction"]
        != joined["frozen_prediction"]
    )

    joined["amp_classification_change"] = (
        joined["amp_prediction"]
        != joined["frozen_prediction"]
    )

    comparisons.append(joined)

    old = joined[
        "fp32_absolute_difference"
    ].to_numpy()

    new = joined[
        "amp_absolute_difference"
    ].to_numpy()

    summary_rows.append({
        "model": name,
        "n": len(joined),
        "fp32_mean_abs_difference": float(old.mean()),
        "amp_mean_abs_difference": float(new.mean()),
        "fp32_max_abs_difference": float(old.max()),
        "amp_max_abs_difference": float(new.max()),
        "fp32_within_1e4": int((old <= 1e-4).sum()),
        "amp_within_1e4": int((new <= 1e-4).sum()),
        "fp32_within_1e5": int((old <= 1e-5).sum()),
        "amp_within_1e5": int((new <= 1e-5).sum()),
        "fp32_classification_changes": int(
            joined["fp32_classification_change"].sum()
        ),
        "amp_classification_changes": int(
            joined["amp_classification_change"].sum()
        ),
        "amp_lower_error_count": int(
            (new < old).sum()
        ),
        "amp_higher_error_count": int(
            (new > old).sum()
        ),
        "amp_equal_error_count": int(
            (new == old).sum()
        ),
        "amp_improves_mean_error": bool(
            new.mean() < old.mean()
        ),
        "amp_strict_reproduction_pass": bool(
            np.all(new <= 1e-4)
        )
    })

comparison_df = pd.concat(
    comparisons,
    ignore_index=True
)

summary_df = pd.DataFrame(summary_rows)

comparison_df.to_csv(
    TABLES / "Table_52A_Three_Way_Probability_Comparison.csv",
    index=False
)

summary_df.to_csv(
    TABLES / "Table_52B_AMP_Reproducibility_Summary.csv",
    index=False
)

# ---------------------------------------------------------------------------
# 9. CATEGORY DIAGNOSTICS
# ---------------------------------------------------------------------------

category_df = (
    comparison_df
    .groupby(["model", "category"], as_index=False)
    .agg(
        n=("join_key", "size"),
        fp32_mean_abs_error=(
            "fp32_absolute_difference", "mean"
        ),
        amp_mean_abs_error=(
            "amp_absolute_difference", "mean"
        ),
        fp32_max_abs_error=(
            "fp32_absolute_difference", "max"
        ),
        amp_max_abs_error=(
            "amp_absolute_difference", "max"
        ),
        amp_classification_changes=(
            "amp_classification_change", "sum"
        )
    )
)

category_df.to_csv(
    TABLES / "Table_52C_Category_Reproducibility.csv",
    index=False
)

# ---------------------------------------------------------------------------
# 10. PUBLICATION-QUALITY DIAGNOSTIC FIGURES
# ---------------------------------------------------------------------------

print("\n[10] Creating diagnostic figures")

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 140,
    "savefig.dpi": 300
})

for name in ["Full_SSL", "NoSSL"]:

    sub = comparison_df[
        comparison_df["model"] == name
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    x = np.arange(len(sub))
    order = np.argsort(
        -sub["fp32_absolute_difference"].to_numpy()
    )

    ax.plot(
        x + 1,
        sub["fp32_absolute_difference"].to_numpy()[order],
        label="Cell 48 full precision",
        linewidth=1.5
    )

    ax.plot(
        x + 1,
        sub["amp_absolute_difference"].to_numpy()[order],
        label="Cell 52 original AMP protocol",
        linewidth=1.5
    )

    ax.axhline(
        1e-4,
        color="gray",
        linestyle="--",
        label="Strict tolerance (1e-4)"
    )

    ax.set_xlabel(
        "Video rank (ordered by full-precision discrepancy)"
    )
    ax.set_ylabel(
        "Absolute difference from frozen probability"
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(
            FIGURES /
            f"Figure_52A_{name}_Precision_Comparison.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

# ---------------------------------------------------------------------------
# 11. AUDIT AND FINAL VERDICT
# ---------------------------------------------------------------------------

verdicts = {}

for _, row in summary_df.iterrows():

    name = row["model"]

    if row["amp_classification_changes"] > 0:
        verdict = (
            "AMP CLASSIFICATION DISAGREEMENT — investigate."
        )
    elif row["amp_strict_reproduction_pass"]:
        verdict = (
            "AMP NUMERICAL REPRODUCTION PASS at 1e-4 "
            "and classification agreement PASS."
        )
    elif row["amp_improves_mean_error"]:
        verdict = (
            "AMP IMPROVES MEAN NUMERICAL AGREEMENT, "
            "but strict 1e-4 reproduction is not established."
        )
    else:
        verdict = (
            "AMP DOES NOT IMPROVE MEAN NUMERICAL AGREEMENT; "
            "investigate window timing, decoder and runtime settings."
        )

    verdicts[name] = verdict

audit = {
    "experiment": "Original AMP inference reproducibility",
    "dataset": "FakeAVCeleb v1.2",
    "n_videos": 48,
    "models": ["Full_SSL", "NoSSL"],
    "original_full_ssl_protocol": (
        "Five-window batch with CUDA AMP"
    ),
    "original_nossl_protocol": (
        "One-window forward passes with CUDA AMP"
    ),
    "thresholds": THRESHOLDS,
    "notebook_sha256": sha256_file(NOTEBOOK),
    "checkpoint_sha256": {
        k: sha256_file(v)
        for k, v in CHECKPOINTS.items()
    },
    "summary": summary_df.to_dict(orient="records"),
    "verdicts": verdicts,
    "limitations": [
        "Media duration and window-start calculations may differ "
        "from the original frozen evaluation.",
        "The runtime software and GPU kernels may differ.",
        "Numerical agreement alone does not prove every "
        "preprocessing operation was identical.",
        "Only 48 selected original test videos were re-evaluated."
    ],
    "training_performed": False,
    "dataset_download_performed": False,
    "created_utc": datetime.now(timezone.utc).isoformat()
}

AUDIT_PATH = (
    LOGS / "Cell52_Final_Mixed_Precision_Audit.json"
)

AUDIT_PATH.write_text(
    json.dumps(audit, indent=2, default=str)
)

print("\n" + "=" * 88)
print("CELL 52 — COMPLETED")
print("=" * 88)

print("\nTHREE-WAY REPRODUCIBILITY SUMMARY")
print(summary_df.to_string(index=False))

print("\nCATEGORY REPRODUCIBILITY")
print(category_df.to_string(index=False))

print("\nFINAL VERDICTS")
for name, verdict in verdicts.items():
    print(name + ":", verdict)

print("\nSAVED FILES")
print("Video predictions:", PRED_PATH)
print("Window predictions:", WINDOW_PATH)
print("Comparison:", TABLES / "Table_52A_Three_Way_Probability_Comparison.csv")
print("Summary:", TABLES / "Table_52B_AMP_Reproducibility_Summary.csv")
print("Figures:", FIGURES)
print("Audit:", AUDIT_PATH)

print("\nTraining: NO")
print("Dataset download: NO")
print("=" * 88)