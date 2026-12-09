# =============================================================================
# CELL 45 — COMPLETE RUNTIME RECOVERY + CODEC NORMALIZATION
# SMD-Net V2 | Scientific Reports
#
# INCLUDES:
#  1. Mount Google Drive
#  2. Install required packages
#  3. Verify frozen dataset metadata
#  4. Recover or create a deterministic 48-video test cohort
#  5. Download only missing original videos from FakeAVCeleb
#  6. Verify original SHA-256 checksums
#  7. Normalize audiovisual encoding to H.264 CRF18 + AAC
#  8. Validate output streams and save reproducibility records
#  9. Resume safely after runtime disconnection
#
# CPU ONLY | NO MODEL TRAINING | NO FULL DATASET DOWNLOAD
# =============================================================================

import sys
import subprocess
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from google.colab import drive

# ---------------------------------------------------------------------------
# 1. MOUNT GOOGLE DRIVE
# ---------------------------------------------------------------------------

print("=" * 95)
print("STEP 1 — GOOGLE DRIVE MOUNTING")
print("=" * 95)

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

if not ROOT.is_dir():
    raise FileNotFoundError(
        f"Project directory not found: {ROOT}"
    )

print("Project directory verified:", ROOT)

# ---------------------------------------------------------------------------
# 2. INSTALL AND VERIFY DEPENDENCIES
# ---------------------------------------------------------------------------

print("\nSTEP 2 — VERIFYING DEPENDENCIES")

try:
    import kagglehub
except ImportError:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "-q",
            "install",
            "kagglehub"
        ],
        check=True
    )
    import kagglehub

ffmpeg_check = subprocess.run(
    ["ffmpeg", "-version"],
    capture_output=True,
    text=True
)

if ffmpeg_check.returncode != 0:
    subprocess.run(
        ["apt-get", "update", "-qq"],
        check=True
    )
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", "ffmpeg"],
        check=True
    )

print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("KaggleHub: available")
print("FFmpeg: available")

# ---------------------------------------------------------------------------
# 3. PROJECT PATHS
# ---------------------------------------------------------------------------

META = (
    ROOT
    / "01_Metadata"
    / "fakeavceleb_final_clean_cohort.csv"
)

OUT = ROOT / "10_Codec_Normalization_Experiment"

ORIGINAL = OUT / "Original"

NORMALIZED = (
    OUT
    / "Normalized_H264_CRF18_AAC"
)

LOGS = OUT / "Logs"

RECOVERED = (
    ROOT
    / "08_Representative_Dataset_Samples"
)

for directory in [
    ORIGINAL,
    NORMALIZED,
    LOGS
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SELECTION_FILE = (
    LOGS
    / "Cell45_Frozen_Cohort_Selection.csv"
)

MANIFEST_FILE = (
    LOGS
    / "Cell45_Processing_Manifest.csv"
)

SUMMARY_FILE = (
    LOGS
    / "Cell45_Experiment_Summary.json"
)

HANDLE = "shreyaty08/fakeavceleb/versions/1"

PREFIX = "FakeAVCeleb_v1.2/FakeAVCeleb_v1.2"

CATEGORIES = {
    "RVRA": "RealVideo-RealAudio",
    "RVFA": "RealVideo-FakeAudio",
    "FVRA": "FakeVideo-RealAudio",
    "FVFA": "FakeVideo-FakeAudio"
}

N_PER_CATEGORY = 12
SEED = 20261010

# ---------------------------------------------------------------------------
# 4. VERIFY FROZEN DATASET METADATA
# ---------------------------------------------------------------------------

print("\nSTEP 3 — LOADING FROZEN DATASET METADATA")

if not META.is_file():
    raise FileNotFoundError(
        f"Frozen metadata missing: {META}"
    )

df = pd.read_csv(META)

required_columns = [
    "relative_path",
    "sha256",
    "split",
    "category_inventory"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing metadata columns: "
        + str(missing_columns)
    )

if len(df) != 21476:
    raise ValueError(
        f"Unexpected cohort size: {len(df)}"
    )

def normalize_category(value):

    value = str(value).strip().lower()

    for code, folder in CATEGORIES.items():

        if value in [
            code.lower(),
            folder.lower()
        ]:
            return code

    return None

df["_category"] = (
    df["category_inventory"]
    .map(normalize_category)
)

test = df[
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower() == "test"
].copy()

if len(test) != 3174:
    raise ValueError(
        f"Unexpected test-set size: {len(test)}"
    )

print("Frozen cohort:", len(df))
print("Test videos:", len(test))

print("\nTest category distribution:")
print(
    test["_category"]
    .value_counts()
    .reindex(CATEGORIES.keys(), fill_value=0)
    .to_string()
)

# ---------------------------------------------------------------------------
# 5. CHECKSUM AND SAFE-PATH UTILITIES
# ---------------------------------------------------------------------------

def safe_relative_path(value):

    text = str(value).replace("\\", "/")

    path = Path(text)

    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
    ):
        raise ValueError(
            f"Unsafe dataset path: {value}"
        )

    return path

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()

def verified(path, expected):

    if not path.is_file():
        return False

    return (
        sha256_file(path).lower()
        == str(expected).lower()
    )

# ---------------------------------------------------------------------------
# 6. RESTORE EXISTING SELECTION OR CREATE A NEW ONE
# ---------------------------------------------------------------------------

print("\nSTEP 4 — RESTORING OR SELECTING TEST COHORT")

if SELECTION_FILE.is_file():

    selected = pd.read_csv(
        SELECTION_FILE
    )

    print("Existing frozen selection restored.")

else:

    selected_parts = []

    for code in CATEGORIES:

        subset = test[
            test["_category"] == code
        ].copy()

        existing_mask = subset[
            "relative_path"
        ].apply(
            lambda x: (
                RECOVERED
                / safe_relative_path(x)
            ).is_file()
        )

        existing = subset[
            existing_mask
        ].sort_values("relative_path")

        chosen_existing = existing.head(1)

        remaining = subset.drop(
            chosen_existing.index
        )

        sampled = remaining.sample(
            n=(
                N_PER_CATEGORY
                - len(chosen_existing)
            ),
            random_state=SEED,
            replace=False
        )

        chosen = pd.concat(
            [
                chosen_existing,
                sampled
            ]
        )

        selected_parts.append(chosen)

    selected = pd.concat(
        selected_parts,
        ignore_index=True
    )

    selected.to_csv(
        SELECTION_FILE,
        index=False
    )

    print("New frozen selection created.")

if len(selected) != 48:
    raise ValueError(
        "Selection must contain exactly 48 videos."
    )

if selected["relative_path"].duplicated().any():
    raise ValueError(
        "Duplicate videos in selection."
    )

selected["_category"] = (
    selected["category_inventory"]
    .map(normalize_category)
)

counts = (
    selected["_category"]
    .value_counts()
    .reindex(CATEGORIES.keys(), fill_value=0)
)

if not (counts == 12).all():
    raise ValueError(
        "Selection is not balanced across categories."
    )

# Verify that restored selection still matches frozen metadata.
metadata_lookup = (
    test.set_index("relative_path")
)

for _, row in selected.iterrows():

    rel = str(row["relative_path"])

    if rel not in metadata_lookup.index:
        raise ValueError(
            f"Selected video not in frozen test set: {rel}"
        )

    frozen_hash = str(
        metadata_lookup.loc[rel, "sha256"]
    ).lower()

    if str(row["sha256"]).lower() != frozen_hash:
        raise ValueError(
            f"Frozen checksum mismatch: {rel}"
        )

print("\nSelected cohort:")
print(counts.to_string())

# ---------------------------------------------------------------------------
# 7. SELECTIVE ORIGINAL VIDEO RECOVERY
# ---------------------------------------------------------------------------

def recover_original(row):

    relative = safe_relative_path(
        row["relative_path"]
    )

    expected_hash = str(
        row["sha256"]
    ).lower()

    destination = ORIGINAL / relative

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # A. Already stored in experiment directory.
    if verified(
        destination,
        expected_hash
    ):
        return destination, "existing_experiment_file"

    # B. Previously recovered representative sample.
    previous = RECOVERED / relative

    if verified(
        previous,
        expected_hash
    ):

        shutil.copy2(
            previous,
            destination
        )

        if not verified(
            destination,
            expected_hash
        ):
            raise RuntimeError(
                "Copied original failed checksum verification."
            )

        return destination, "previously_recovered"

    # C. Download only this particular original MP4.
    remote_path = (
        PREFIX
        + "/"
        + relative.as_posix()
    )

    downloaded = Path(
        kagglehub.dataset_download(
            HANDLE,
            path=remote_path
        )
    )

    if not downloaded.is_file():
        raise RuntimeError(
            f"Selective download did not return a file: {remote_path}"
        )

    if not verified(
        downloaded,
        expected_hash
    ):
        raise RuntimeError(
            f"Original file checksum mismatch: {remote_path}"
        )

    shutil.copy2(
        downloaded,
        destination
    )

    if not verified(
        destination,
        expected_hash
    ):
        raise RuntimeError(
            "Downloaded file failed Drive-copy verification."
        )

    return destination, "selective_kaggle_download"

# ---------------------------------------------------------------------------
# 8. FFPROBE VALIDATION
# ---------------------------------------------------------------------------

def probe_media(path):

    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries",
        (
            "stream=index,codec_type,codec_name,"
            "width,height,sample_rate,channels"
        ),
        "-of", "json",
        str(path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"FFprobe failed: {path}"
        )

    return json.loads(
        result.stdout
    )

def validate_normalized(path):

    if (
        not path.is_file()
        or path.stat().st_size == 0
    ):
        return False

    try:

        probe = probe_media(path)

        streams = probe.get(
            "streams",
            []
        )

        video = [
            s for s in streams
            if s.get("codec_type") == "video"
        ]

        audio = [
            s for s in streams
            if s.get("codec_type") == "audio"
        ]

        if len(video) != 1 or len(audio) != 1:
            return False

        if video[0].get("codec_name") != "h264":
            return False

        if audio[0].get("codec_name") != "aac":
            return False

        if int(
            audio[0].get("sample_rate", 0)
        ) != 16000:
            return False

        if int(
            audio[0].get("channels", 0)
        ) != 1:
            return False

        return True

    except Exception:
        return False

# ---------------------------------------------------------------------------
# 9. AUDIOVISUAL ENCODING NORMALIZATION
# ---------------------------------------------------------------------------

def normalize_video(source, destination):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if validate_normalized(destination):
        return "already_normalized"

    temporary = destination.with_name(
        destination.stem
        + ".temporary.mp4"
    )

    if temporary.exists():
        temporary.unlink()

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(source),

        "-map", "0:v:0",
        "-map", "0:a:0",

        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",

        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "16000",
        "-ac", "1",

        "-map_metadata", "-1",
        "-movflags", "+faststart",

        str(temporary)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        if temporary.exists():
            temporary.unlink()

        raise RuntimeError(
            "FFmpeg error: "
            + result.stderr[-1000:]
        )

    if not validate_normalized(temporary):

        if temporary.exists():
            temporary.unlink()

        raise RuntimeError(
            "Normalized video failed stream validation."
        )

    temporary.replace(destination)

    return "newly_normalized"

# ---------------------------------------------------------------------------
# 10. PROCESS OR RESUME ALL 48 VIDEOS
# ---------------------------------------------------------------------------

print("\nSTEP 5 — RECOVERING AND NORMALIZING VIDEOS")

previous_records = {}

if MANIFEST_FILE.is_file():

    previous_manifest = pd.read_csv(
        MANIFEST_FILE
    )

    for _, record in previous_manifest.iterrows():

        previous_records[
            str(record["relative_path"])
        ] = record.to_dict()

records = []

for i, row in selected.iterrows():

    code = row["_category"]

    relative = safe_relative_path(
        row["relative_path"]
    )

    print(
        f"\n[{i+1:02d}/48] "
        f"{code} | {relative.name}"
    )

    original_path = ORIGINAL / relative

    normalized_path = NORMALIZED / relative

    expected_hash = str(
        row["sha256"]
    ).lower()

    record = {
        "category": code,
        "split": "test",
        "relative_path": relative.as_posix(),
        "expected_sha256": expected_hash,
        "original_path": str(original_path),
        "normalized_path": str(normalized_path),
        "original_sha256_verified": False,
        "original_recovery_method": "",
        "normalization_action": "",
        "normalized_sha256": "",
        "status": "pending",
        "error": ""
    }

    try:

        source, recovery_method = recover_original(
            row
        )

        record[
            "original_recovery_method"
        ] = recovery_method

        record[
            "original_sha256_verified"
        ] = True

        action = normalize_video(
            source,
            normalized_path
        )

        record[
            "normalization_action"
        ] = action

        record[
            "normalized_sha256"
        ] = sha256_file(normalized_path)

        record["status"] = "complete"

        print(
            "  Original: SHA-256 verified"
        )

        print(
            "  Normalized: H.264 + AAC verified"
        )

        print(
            "  Action:", action
        )

    except Exception as error:

        record["status"] = "failed"

        record["error"] = str(error)[:1000]

        print(
            "  FAILED:", record["error"]
        )

    records.append(record)

    # Persist all progress after each processed file.
    pd.DataFrame(records).to_csv(
        MANIFEST_FILE,
        index=False
    )

# ---------------------------------------------------------------------------
# 11. FINAL VERIFICATION
# ---------------------------------------------------------------------------

print("\nSTEP 6 — FINAL VERIFICATION")

results = pd.DataFrame(records)

complete = results[
    results["status"] == "complete"
]

failed = results[
    results["status"] == "failed"
]

category_counts = (
    complete["category"]
    .value_counts()
    .reindex(CATEGORIES.keys(), fill_value=0)
)

summary = {
    "experiment": (
        "Paired audiovisual encoding normalization"
    ),
    "project": "SMD-Net V2",
    "target_journal": "Scientific Reports",
    "dataset": "FakeAVCeleb v1.2",
    "frozen_cohort_size": 21476,
    "frozen_test_size": 3174,
    "selection_seed": SEED,
    "selected_videos": 48,
    "completed_videos": int(len(complete)),
    "failed_videos": int(len(failed)),
    "completed_by_category": {
        k: int(v)
        for k, v in category_counts.items()
    },
    "video_codec": "H.264",
    "video_crf": 18,
    "video_preset": "medium",
    "audio_codec": "AAC",
    "audio_bitrate": "192k",
    "audio_sample_rate_hz": 16000,
    "audio_channels": 1,
    "original_sha256_verified": bool(
        complete["original_sha256_verified"].all()
    ) if len(complete) else False,
    "interpretation_note": (
        "This experiment changes both video and audio "
        "encoding. Prediction differences cannot be "
        "attributed exclusively to video codec effects."
    ),
    "model_training_performed": False,
    "full_dataset_download_performed": False,
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

with open(
    SUMMARY_FILE,
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\n" + "=" * 95)
print("CELL 45 — FINAL EXPERIMENT SUMMARY")
print("=" * 95)

print("Selected:", 48)
print("Completed:", len(complete))
print("Failed:", len(failed))

print("\nCompleted per category:")
print(category_counts.to_string())

print("\nManifest:")
print(MANIFEST_FILE)

print("\nSummary:")
print(SUMMARY_FILE)

if len(failed):

    print("\nFailed files:")

    print(
        failed[
            [
                "category",
                "relative_path",
                "error"
            ]
        ].to_string(index=False)
    )

if len(complete) == 48:

    print("\nSUCCESS: All 48 paired videos are ready.")
    print("Next: Full SSL and NoSSL frozen-model inference.")

else:

    print(
        "\nINCOMPLETE: Re-run this same cell "
        "to retry failed videos."
    )

print("\nNo training was performed.")
print("=" * 95)