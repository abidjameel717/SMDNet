# ============================================================
# R16A-3A — Dataset Recovery and SHA-256 Verification
# ============================================================

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

import pandas as pd
import subprocess
import hashlib
import shutil
import json
import time
import sys
import os

START = time.time()

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
AUDIT_DIR = REVISION / "R16A_FFprobe_Audit"
LOCAL_WORK = Path("/content/R16A_FFprobe_Work")

AUDIT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_WORK.mkdir(parents=True, exist_ok=True)

DATASET_HANDLE = "shreyaty08/fakeavceleb/versions/1"

print("=" * 70)
print("R16A-3A — DATASET RECOVERY AND HASH VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. Load frozen audited split
# ------------------------------------------------------------

SPLIT_FILE = (
    PROJECT / "02_Splits" /
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

assert SPLIT_FILE.is_file()

split_df = pd.read_csv(SPLIT_FILE)

audit_df = split_df[
    split_df["split"].isin(["validation", "test"])
].copy().reset_index(drop=True)

assert len(split_df) == 21476
assert len(audit_df) == 6411
assert audit_df["relative_path"].is_unique
assert audit_df["sha256"].notna().all()

assert (audit_df["split"] == "validation").sum() == 3237
assert (audit_df["split"] == "test").sum() == 3174

print("\n[1] Frozen audit cohort")

print(pd.crosstab(
    audit_df["split"],
    audit_df["binary_label"],
    margins=True
))

# ------------------------------------------------------------
# 2. Install KaggleHub if required
# ------------------------------------------------------------

print("\n[2] KaggleHub environment")

try:
    import kagglehub

except ImportError:

    subprocess.run(
        [
            sys.executable,
            "-m", "pip", "-q",
            "install", "kagglehub==1.0.2"
        ],
        check=True
    )

    import kagglehub

from importlib.metadata import version

print("KaggleHub version:", version("kagglehub"))
print("Dataset handle:", DATASET_HANDLE)

# ------------------------------------------------------------
# 3. Check local storage
# ------------------------------------------------------------

print("\n[3] Local storage")

free_gb = shutil.disk_usage(
    "/content"
).free / 1024**3

print(f"Available local space: {free_gb:.2f} GB")

# ------------------------------------------------------------
# 4. Restore exact historical dataset version
# ------------------------------------------------------------

print("\n[4] Recovering FakeAVCeleb v1.2")

CACHE_ROOT = Path(
    "/root/.cache/kagglehub/datasets/"
    "shreyaty08/fakeavceleb/versions/1"
)

HISTORICAL_ROOT = (
    CACHE_ROOT /
    "FakeAVCeleb_v1.2" /
    "FakeAVCeleb_v1.2"
)

sample_paths = audit_df[
    "relative_path"
].head(10).tolist()

def valid_root(root):

    return (
        root.is_dir()
        and all(
            (root / rel).is_file()
            for rel in sample_paths
        )
    )

if valid_root(HISTORICAL_ROOT):

    DATA_ROOT = HISTORICAL_ROOT

    print("Using existing historical dataset cache.")

else:

    print("Downloading pinned dataset version...")

    downloaded_root = Path(
        kagglehub.dataset_download(DATASET_HANDLE)
    )

    print("Download location:", downloaded_root)

    candidates = [
        HISTORICAL_ROOT,
        downloaded_root,
        downloaded_root / "FakeAVCeleb_v1.2",
        downloaded_root /
        "FakeAVCeleb_v1.2" /
        "FakeAVCeleb_v1.2"
    ]

    DATA_ROOT = next(
        (
            root for root in candidates
            if valid_root(root)
        ),
        None
    )

    if DATA_ROOT is None:

        first_relative = Path(sample_paths[0])

        for match in downloaded_root.rglob(
            first_relative.name
        ):

            candidate = match.parents[
                len(first_relative.parts) - 1
            ]

            if valid_root(candidate):

                DATA_ROOT = candidate
                break

    assert DATA_ROOT is not None, (
        "Could not identify the dataset root."
    )

print("\nVerified dataset root:")
print(DATA_ROOT)

# ------------------------------------------------------------
# 5. Check all required original videos
# ------------------------------------------------------------

print("\n[5] Original media availability")

audit_df["recovered_path"] = audit_df[
    "relative_path"
].map(
    lambda rel: str(DATA_ROOT / rel)
)

audit_df["file_exists"] = [
    Path(p).is_file()
    for p in tqdm(
        audit_df["recovered_path"],
        desc="Checking original files"
    )
]

available = int(audit_df["file_exists"].sum())
missing = len(audit_df) - available

print("Available:", available)
print("Missing:", missing)

if missing:

    missing_path = (
        AUDIT_DIR / "R16A3A_Missing_Media.csv"
    )

    audit_df.loc[
        ~audit_df["file_exists"],
        ["split", "relative_path", "sha256"]
    ].to_csv(missing_path, index=False)

    print("Missing file report:", missing_path)

assert missing == 0, (
    "Some original videos are missing. "
    "Do not proceed with re-encoding."
)

# ------------------------------------------------------------
# 6. SHA-256 verification function
# ------------------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def verify_original(record):

    path = Path(record["recovered_path"])

    expected = str(
        record["sha256"]
    ).strip().lower()

    try:

        actual = sha256_file(path)

        return {
            "split": record["split"],
            "binary_label": record["binary_label"],
            "relative_path": record["relative_path"],
            "recovered_path": str(path),
            "size_bytes": path.stat().st_size,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "hash_match": actual == expected,
            "error": ""
        }

    except Exception as exc:

        return {
            "split": record["split"],
            "binary_label": record["binary_label"],
            "relative_path": record["relative_path"],
            "recovered_path": str(path),
            "size_bytes": 0,
            "expected_sha256": expected,
            "actual_sha256": "",
            "hash_match": False,
            "error": str(exc)
        }

# ------------------------------------------------------------
# 7. Verify all original media hashes
# ------------------------------------------------------------

print("\n[6] SHA-256 verification")

WORKERS = min(4, os.cpu_count() or 2)

records = audit_df[
    [
        "split",
        "binary_label",
        "relative_path",
        "recovered_path",
        "sha256"
    ]
].to_dict("records")

with ThreadPoolExecutor(
    max_workers=WORKERS
) as executor:

    verification = list(
        tqdm(
            executor.map(
                verify_original,
                records
            ),
            total=len(records),
            desc="Verifying original media hashes"
        )
    )

verification_df = pd.DataFrame(verification)

verified_count = int(
    verification_df["hash_match"].sum()
)

mismatch_count = (
    len(verification_df) - verified_count
)

print("\nHash verification by partition:")

print(pd.crosstab(
    verification_df["split"],
    verification_df["hash_match"],
    margins=True
))

print("\nVerified hashes:", verified_count)
print("Failed hashes:", mismatch_count)

# ------------------------------------------------------------
# 8. Save compact verification evidence
# ------------------------------------------------------------

print("\n[7] Saving recovery evidence")

verification_path = (
    AUDIT_DIR /
    "R16A3A_Original_Media_Hash_Verification.csv"
)

verification_df.to_csv(
    verification_path,
    index=False
)

if mismatch_count:

    mismatch_path = (
        AUDIT_DIR /
        "R16A3A_Hash_Mismatches.csv"
    )

    verification_df.loc[
        ~verification_df["hash_match"]
    ].to_csv(
        mismatch_path,
        index=False
    )

    print("Hash mismatch report:", mismatch_path)

# ------------------------------------------------------------
# 9. Save verified local processing manifest
# ------------------------------------------------------------

manifest = audit_df.merge(
    verification_df[
        [
            "relative_path",
            "actual_sha256",
            "hash_match",
            "size_bytes"
        ]
    ],
    on="relative_path",
    how="left",
    validate="one_to_one"
)

manifest_path = (
    LOCAL_WORK /
    "R16A_Verified_Media_Manifest.csv"
)

manifest.to_csv(
    manifest_path,
    index=False
)

# ------------------------------------------------------------
# 10. Save dataset recovery report
# ------------------------------------------------------------

summary = {
    "dataset_handle": DATASET_HANDLE,
    "dataset_root": str(DATA_ROOT),
    "kagglehub_version": version("kagglehub"),
    "split_file_sha256": sha256_file(SPLIT_FILE),
    "audit_cohort": int(len(audit_df)),
    "validation_videos": 3237,
    "test_videos": 3174,
    "available_original_media": available,
    "missing_original_media": missing,
    "verified_sha256": verified_count,
    "failed_sha256": mismatch_count,
    "all_original_media_verified": (
        verified_count == 6411
    ),
    "total_audit_media_gib": float(
        verification_df["size_bytes"].sum()
        / 1024**3
    ),
    "model_training_performed": False,
    "model_inference_performed": False,
    "videos_reencoded": False,
    "existing_results_modified": False,
    "runtime_seconds": time.time() - START
}

report_path = (
    AUDIT_DIR /
    "R16A3A_Dataset_Recovery_Report.json"
)

with open(report_path, "w") as f:

    json.dump(summary, f, indent=2)

# ------------------------------------------------------------
# 11. Final verification
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R16A-3A SUMMARY")
print("=" * 70)

print("Dataset:", DATASET_HANDLE)
print("Dataset root:", DATA_ROOT)
print("Audit cohort:", len(audit_df))
print("Available original media:", available)
print("Missing original media:", missing)
print("Verified SHA-256 hashes:", verified_count)
print("Failed SHA-256 hashes:", mismatch_count)

print(
    "Audit media size:",
    f"{summary['total_audit_media_gib']:.3f} GB"
)

print(
    "Remaining local storage:",
    f"{shutil.disk_usage('/content').free / 1024**3:.2f} GB"
)

print("Verification evidence:", verification_path)
print("Verified manifest:", manifest_path)
print("Recovery report:", report_path)

print("Model training performed: NO")
print("Model inference performed: NO")
print("Videos re-encoded: NO")
print("Existing results modified: NO")

print(
    f"Runtime: {(time.time() - START) / 60:.2f} minutes"
)

assert verified_count == 6411, (
    "Original media verification failed. "
    "Inspect the mismatch report before proceeding."
)

print("\nALL 6,411 ORIGINAL VIDEOS VERIFIED")
print("R16A-3A COMPLETED SUCCESSFULLY")