# ============================================================
# R16A-1 — Environment and Existing Files Verification
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import shutil
import subprocess
import pandas as pd
import os
import time

START = time.time()

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
AUDIT_DIR = REVISION / "R16A_FFprobe_Audit"

AUDIT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("R16A-1 — ENVIRONMENT AND FILE VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. Verify project directory
# ------------------------------------------------------------

assert PROJECT.is_dir(), f"Project not found: {PROJECT}"

print("\n[1] Project directory")
print("FOUND:", PROJECT)

# ------------------------------------------------------------
# 2. Verify FFmpeg and FFprobe
# ------------------------------------------------------------

print("\n[2] Media-processing tools")

if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
    subprocess.run(
        ["apt-get", "-qq", "update"],
        check=True
    )
    subprocess.run(
        ["apt-get", "-qq", "install", "-y", "ffmpeg"],
        check=True
    )

for tool in ["ffmpeg", "ffprobe"]:
    result = subprocess.run(
        [tool, "-version"],
        capture_output=True,
        text=True,
        check=True
    )
    print(result.stdout.splitlines()[0])

# ------------------------------------------------------------
# 3. Locate required experimental evidence
# ------------------------------------------------------------

print("\n[3] Required evidence files")

REQUIRED_FILES = {
    "Audited split":
        "fakeavceleb_source_disjoint_split_seed42_media_audited.csv",

    "Original re-encoding code":
        "Original_Cell56.py",

    "Paired test predictions":
        "Cell56_paired_video_predictions.csv",

    "Normalized validation predictions":
        "R13C_Validation_Normalized_Predictions.csv",

    "Frozen normalized thresholds":
        "R14A_Frozen_Normalized_Thresholds.json",

    "Independent test predictions":
        "R14B_Test_Predictions_All_Threshold_Policies.csv"
}

LOCATED = {}

for label, filename in REQUIRED_FILES.items():

    matches = sorted(PROJECT.rglob(filename))

    if matches:
        LOCATED[label] = matches[0]
        print(f"\nFOUND: {label}")

        for path in matches:
            print(" ", path)

    else:
        print(f"\nMISSING: {label}")
        print(" ", filename)

# ------------------------------------------------------------
# 4. Verify validation and test cohorts
# ------------------------------------------------------------

print("\n[4] Dataset cohort verification")

if "Audited split" in LOCATED:

    split_df = pd.read_csv(LOCATED["Audited split"])

    print("Total audited records:", len(split_df))
    print("Available columns:")
    print(split_df.columns.tolist())

    if "split" in split_df.columns:

        print("\nPartition counts:")
        print(split_df["split"].value_counts())

        if "label" in split_df.columns:

            print("\nPartition and class counts:")
            print(
                pd.crosstab(
                    split_df["split"],
                    split_df["label"]
                )
            )

# ------------------------------------------------------------
# 5. Search for existing media files
# ------------------------------------------------------------

print("\n[5] Existing media locations")

SEARCH_ROOTS = [
    PROJECT,
    Path("/content/fakeavceleb"),
    Path("/content/FakeAVCeleb"),
    Path("/content/FakeAVCeleb_v1.2"),
    Path("/content/normalized"),
    Path("/content/reencoded"),
    Path("/content/codec_normalized"),
    Path("/root/.cache/kagglehub/datasets"),
    Path("/tmp")
]

MEDIA_EXTENSIONS = {
    ".mp4", ".avi", ".mov",
    ".mkv", ".webm", ".m4v"
}

media_inventory = []

for root in SEARCH_ROOTS:

    if not root.is_dir():
        continue

    print(f"\nSearching: {root}")

    count = 0

    for current_dir, dirs, files in os.walk(
        root,
        followlinks=False
    ):

        dirs[:] = [
            d for d in dirs
            if d not in {
                ".git",
                "__pycache__",
                ".ipynb_checkpoints"
            }
        ]

        media_files = [
            f for f in files
            if Path(f).suffix.lower()
            in MEDIA_EXTENSIONS
        ]

        if media_files:

            count += len(media_files)

            media_inventory.append({
                "directory": current_dir,
                "media_count": len(media_files),
                "example_file": media_files[0]
            })

    print("Media files found:", count)

# ------------------------------------------------------------
# 6. Check available storage
# ------------------------------------------------------------

print("\n[6] Available storage")

for location in ["/content", "/content/drive"]:

    total, used, free = shutil.disk_usage(location)

    print(
        f"{location}: "
        f"{free / 1024**3:.2f} GB free"
    )

# ------------------------------------------------------------
# 7. Save media inventory
# ------------------------------------------------------------

inventory_df = pd.DataFrame(
    media_inventory,
    columns=[
        "directory",
        "media_count",
        "example_file"
    ]
)

inventory_path = (
    AUDIT_DIR / "R16A_Existing_Media_Inventory.csv"
)

inventory_df.to_csv(inventory_path, index=False)

if not inventory_df.empty:

    print("\nLargest media directories:")

    print(
        inventory_df.sort_values(
            "media_count",
            ascending=False
        ).head(20).to_string(index=False)
    )

else:
    print("\nNo existing media files located.")

# ------------------------------------------------------------
# 8. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R16A-1 SUMMARY")
print("=" * 70)

print(
    "Required evidence located:",
    f"{len(LOCATED)}/{len(REQUIRED_FILES)}"
)

print("Media directories:", len(inventory_df))
print("Inventory saved:", inventory_path)

print(
    f"Runtime: {time.time() - START:.2f} seconds"
)

print("Existing experimental results modified: NO")
print("Model training performed: NO")
print("Model inference performed: NO")

print("\nR16A-1 COMPLETED")