# =============================================================================
# CELL 46 — AUTOMATIC RECOVERY AND INFERENCE-READINESS AUDIT
# SMD-Net V2 | Scientific Reports
#
# STANDALONE AFTER CELL 45
# CPU ONLY | NO TRAINING | NO DATASET DOWNLOAD
# =============================================================================

import os
import json
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/SMDNet_V2_ScientificReports")
EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"

LOGS.mkdir(parents=True, exist_ok=True)

MANIFEST = LOGS / "Cell45_Processing_Manifest.csv"
REPORT_JSON = LOGS / "Cell46_Inference_Readiness_Report.json"
REPORT_CSV = LOGS / "Cell46_Model_Artifact_Inventory.csv"

if not ROOT.is_dir():
    raise FileNotFoundError(f"Project not found: {ROOT}")

if not MANIFEST.is_file():
    raise FileNotFoundError(
        "Cell 45 manifest not found. Run Cell 45 before Cell 46."
    )

df = pd.read_csv(MANIFEST)

required = [
    "category", "relative_path", "expected_sha256",
    "original_path", "normalized_path", "status"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Manifest missing columns: {missing}")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def probe(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=codec_type,codec_name,sample_rate,channels",
            "-of", "json", str(path)
        ],
        capture_output=True,
        text=True
    )
    if result.returncode:
        return None
    return json.loads(result.stdout)

print("=" * 85)
print("CELL 46 — MODEL AND PAIRED-MEDIA READINESS")
print("=" * 85)

media_checks = []

for _, row in df.iterrows():
    original = Path(str(row["original_path"]))
    normalized = Path(str(row["normalized_path"]))
    expected = str(row["expected_sha256"]).lower()

    original_ok = (
        original.is_file()
        and sha256_file(original).lower() == expected
    )

    normalized_ok = False

    if normalized.is_file() and normalized.stat().st_size > 0:
        info = probe(normalized)
        if info:
            streams = info.get("streams", [])
            v = [s for s in streams if s.get("codec_type") == "video"]
            a = [s for s in streams if s.get("codec_type") == "audio"]
            normalized_ok = (
                len(v) == 1 and len(a) == 1
                and v[0].get("codec_name") == "h264"
                and a[0].get("codec_name") == "aac"
                and str(a[0].get("sample_rate")) == "16000"
                and int(a[0].get("channels", 0)) == 1
            )

    media_checks.append({
        "category": row["category"],
        "relative_path": row["relative_path"],
        "original_verified": original_ok,
        "normalized_verified": normalized_ok,
        "paired_ready": original_ok and normalized_ok
    })

media_df = pd.DataFrame(media_checks)

media_df.to_csv(
    LOGS / "Cell46_Paired_Media_Verification.csv",
    index=False
)

# Discover checkpoint and source files without loading models.
checkpoint_extensions = {".pt", ".pth", ".ckpt", ".safetensors"}
source_extensions = {".ipynb", ".py"}
artifact_extensions = checkpoint_extensions | source_extensions

skip_dirs = {
    "Original",
    "Normalized_H264_CRF18_AAC",
    ".ipynb_checkpoints",
    "__pycache__"
}

artifacts = []

for directory, subdirs, filenames in os.walk(ROOT):
    subdirs[:] = [
        d for d in subdirs
        if d not in skip_dirs
    ]

    for filename in filenames:
        path = Path(directory) / filename

        if path.suffix.lower() not in artifact_extensions:
            continue

        artifacts.append({
            "file": filename,
            "relative_path": str(path.relative_to(ROOT)),
            "type": (
                "checkpoint"
                if path.suffix.lower() in checkpoint_extensions
                else "source"
            ),
            "size_mb": round(path.stat().st_size / 1048576, 3)
        })

artifact_df = pd.DataFrame(
    artifacts,
    columns=["file", "relative_path", "type", "size_mb"]
)

artifact_df.to_csv(REPORT_CSV, index=False)

checkpoint_count = int(
    (artifact_df["type"] == "checkpoint").sum()
)

source_count = int(
    (artifact_df["type"] == "source").sum()
)

ready_count = int(media_df["paired_ready"].sum())

report = {
    "project": "SMD-Net V2",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "selected_videos": int(len(df)),
    "verified_paired_videos": ready_count,
    "checkpoint_files_found": checkpoint_count,
    "source_files_found": source_count,
    "full_ssl_frozen_threshold": 0.75732421875,
    "nossl_frozen_threshold": 0.556396484375,
    "thresholds_source": "Previously frozen experimental results",
    "inference_executed": False,
    "model_predictions_generated": False,
    "next_requirement": (
        "Identify and verify the exact saved model architecture, "
        "checkpoint, audiovisual preprocessing, five-window "
        "aggregation and video-level prediction procedure."
    ),
    "artifacts": artifacts
}

with open(REPORT_JSON, "w") as f:
    json.dump(report, f, indent=2)

print(f"\nSelected videos: {len(df)}")
print(f"Verified original + normalized pairs: {ready_count}")
print(f"Checkpoint files found: {checkpoint_count}")
print(f"Python/notebook source files found: {source_count}")

print("\nCheckpoint inventory:")
if checkpoint_count:
    print(
        artifact_df[
            artifact_df["type"] == "checkpoint"
        ].to_string(index=False)
    )
else:
    print("No checkpoint files discovered.")

print("\nSource inventory:")
if source_count:
    print(
        artifact_df[
            artifact_df["type"] == "source"
        ].to_string(index=False)
    )
else:
    print("No source files discovered.")

print("\nReadiness report:", REPORT_JSON)
print("Artifact inventory:", REPORT_CSV)

if ready_count != 48:
    print(
        "\nACTION REQUIRED: Some paired videos are missing. "
        "Rerun Cell 45."
    )
elif checkpoint_count == 0:
    print(
        "\nACTION REQUIRED: Locate the trained checkpoints "
        "before running inference."
    )
else:
    print(
        "\nMEDIA READY. Checkpoint files were discovered. "
        "The exact inference code must still be verified "
        "before producing model predictions."
    )

print("\nNo training or inference was performed.")
print("=" * 85)