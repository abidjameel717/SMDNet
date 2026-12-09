# ============================================================
# R16A-2 — Original Configuration and Dataset Recovery Audit
# ============================================================

from pathlib import Path
import pandas as pd
import hashlib
import json
import re
import shutil
import time

START = time.time()

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
AUDIT_DIR = REVISION / "R16A_FFprobe_Audit"

LOCAL_WORK = Path("/content/R16A_FFprobe_Work")

AUDIT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_WORK.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("R16A-2 — CONFIGURATION AND DATASET RECOVERY AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. Load original audited split
# ------------------------------------------------------------

SPLIT_FILE = (
    PROJECT / "02_Splits" /
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

assert SPLIT_FILE.is_file(), "Audited split missing."

df = pd.read_csv(SPLIT_FILE)

audit_df = df[
    df["split"].isin(["validation", "test"])
].copy()

assert len(df) == 21476
assert len(audit_df) == 6411

assert audit_df["relative_path"].is_unique
assert audit_df["sha256"].notna().all()

print("\n[1] Cohort verification")

print(pd.crosstab(
    audit_df["split"],
    audit_df["binary_label"],
    margins=True
))

# ------------------------------------------------------------
# 2. Inspect original media properties
# ------------------------------------------------------------

print("\n[2] Original media properties")

properties = [
    "video_codec",
    "fps",
    "resolution",
    "audio_codec",
    "audio_sample_rate",
    "audio_channels"
]

for column in properties:

    print(f"\nProperty: {column}")

    if column in audit_df.columns:

        print(pd.crosstab(
            audit_df[column],
            audit_df["split"],
            dropna=False
        ))

# ------------------------------------------------------------
# 3. Check missing original metadata
# ------------------------------------------------------------

print("\n[3] Missing metadata values")

metadata_columns = [
    "width",
    "height",
    "fps",
    "frame_count",
    "duration_sec",
    "video_codec",
    "audio_codec",
    "audio_sample_rate",
    "audio_channels",
    "sha256"
]

print(
    audit_df[metadata_columns]
    .isna()
    .sum()
    .to_string()
)

# ------------------------------------------------------------
# 4. Inspect historical dataset paths
# ------------------------------------------------------------

print("\n[4] Historical dataset paths")

for column in [
    "absolute_path",
    "relative_path",
    "path"
]:

    if column in audit_df.columns:

        print(f"\nColumn: {column}")

        for value in audit_df[column].head(3):

            print(value)

# ------------------------------------------------------------
# 5. Check original media availability
# ------------------------------------------------------------

print("\n[5] Original media availability")

existing_count = 0
missing_count = 0

for value in audit_df["absolute_path"]:

    if pd.notna(value) and Path(str(value)).is_file():

        existing_count += 1

    else:

        missing_count += 1

print("Available original paths:", existing_count)
print("Missing original paths:", missing_count)

# ------------------------------------------------------------
# 6. Inspect exact historical re-encoding code
# ------------------------------------------------------------

print("\n[6] Historical re-encoding configuration")

ORIGINAL_CODE = (
    REVISION / "Code" / "Original_Cell56.py"
)

assert ORIGINAL_CODE.is_file()

source = ORIGINAL_CODE.read_text(
    encoding="utf-8",
    errors="replace"
)

lines = source.splitlines()

patterns = [
    "ffmpeg",
    "libx264",
    "yuv420p",
    "-crf",
    "-preset",
    "-movflags",
    "-threads",
    "-map",
    "192k",
    "16000",
    "ffprobe"
]

selected_lines = set()

for i, line in enumerate(lines):

    if any(p.lower() in line.lower()
           for p in patterns):

        selected_lines.update(
            range(
                max(0, i - 4),
                min(len(lines), i + 6)
            )
        )

for i in sorted(selected_lines):

    print(f"{i + 1:04d}: {lines[i]}")

code_sha256 = hashlib.sha256(
    ORIGINAL_CODE.read_bytes()
).hexdigest()

print("\nOriginal code SHA-256:", code_sha256)

# ------------------------------------------------------------
# 7. Locate previous recovery scripts and reports
# ------------------------------------------------------------

print("\n[7] Previous dataset recovery evidence")

recovery_files = []

for folder in [
    REVISION / "Code",
    REVISION / "Logs"
]:

    if not folder.is_dir():
        continue

    for path in sorted(folder.iterdir()):

        if path.is_file() and any(
            term in path.name.lower()
            for term in [
                "r12",
                "r13a",
                "r13b",
                "recovery",
                "restore",
                "dataset",
                "signature"
            ]
        ):

            recovery_files.append(path)
            print(path)

# ------------------------------------------------------------
# 8. Inspect previous dataset recovery configuration
# ------------------------------------------------------------

print("\n[8] Dataset recovery configuration")

recovery_patterns = [
    "kagglehub",
    "dataset_download",
    "kaggle datasets download",
    "fakeavceleb",
    "dataset_root",
    "data_root",
    "libx264",
    "ffmpeg_version"
]

for path in recovery_files:

    if path.suffix.lower() not in {
        ".py", ".json", ".txt", ".md", ".log"
    }:

        continue

    if path.stat().st_size > 2 * 1024**2:

        continue

    content = path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    matches = []

    for i, line in enumerate(content.splitlines()):

        if any(
            p.lower() in line.lower()
            for p in recovery_patterns
        ):

            # Avoid printing possible credential lines
            if any(
                secret in line.lower()
                for secret in [
                    "password",
                    "token",
                    "secret",
                    "api_key",
                    "authorization"
                ]
            ):
                continue

            matches.append(
                f"{i + 1}: {line[:350]}"
            )

    if matches:

        print(f"\nFILE: {path.name}")

        for line in matches[:20]:

            print(line)

# ------------------------------------------------------------
# 9. Check available storage
# ------------------------------------------------------------

print("\n[9] Storage verification")

local_free = shutil.disk_usage(
    "/content"
).free / 1024**3

drive_free = shutil.disk_usage(
    "/content/drive"
).free / 1024**3

print(f"Colab free space: {local_free:.3f} GB")
print(f"Drive free space: {drive_free:.3f} GB")

print("Temporary processing directory:", LOCAL_WORK)

# ------------------------------------------------------------
# 10. Save compact audit manifest locally
# ------------------------------------------------------------

manifest_columns = [
    "split",
    "binary_label",
    "relative_path",
    "sha256",
    "video_codec",
    "width",
    "height",
    "fps",
    "frame_count",
    "duration_sec",
    "audio_codec",
    "audio_sample_rate",
    "audio_channels"
]

manifest_path = (
    LOCAL_WORK / "R16A_Audit_Manifest.csv"
)

audit_df[manifest_columns].to_csv(
    manifest_path,
    index=False
)

# ------------------------------------------------------------
# 11. Save compact summary to Google Drive
# ------------------------------------------------------------

summary = {
    "total_audit_videos": int(len(audit_df)),
    "validation_videos": int(
        (audit_df["split"] == "validation").sum()
    ),
    "test_videos": int(
        (audit_df["split"] == "test").sum()
    ),
    "existing_original_paths": existing_count,
    "missing_original_paths": missing_count,
    "original_code_sha256": code_sha256,
    "recovery_files": [
        str(p) for p in recovery_files
    ],
    "local_free_gb": local_free,
    "drive_free_gb": drive_free,
    "model_training_performed": False,
    "model_inference_performed": False,
    "existing_results_modified": False
}

summary_path = (
    AUDIT_DIR / "R16A2_Configuration_Report.json"
)

with open(summary_path, "w") as f:

    json.dump(summary, f, indent=2)

# ------------------------------------------------------------
# 12. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R16A-2 SUMMARY")
print("=" * 70)

print("Audit cohort:", len(audit_df))
print("Available original media:", existing_count)
print("Missing original media:", missing_count)
print("Recovery evidence files:", len(recovery_files))
print("Local manifest:", manifest_path)
print("Configuration report:", summary_path)

print("Existing results modified: NO")
print("Model training performed: NO")
print("Model inference performed: NO")
print("Videos downloaded: NO")
print("Videos re-encoded: NO")

print(f"Runtime: {time.time() - START:.2f} seconds")

print("\nR16A-2 COMPLETED")