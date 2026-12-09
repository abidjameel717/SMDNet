# ============================================================
# REVISION CELL R12
# Restore and Verify Original FakeAVCeleb Validation Cohort
# ============================================================

import sys
import subprocess
import hashlib
import shutil
import json
import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
RECOVERY = REVISION / "Recovery"
LOGS = REVISION / "Logs"

RECOVERY.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

SPLIT_FILE = (
    PROJECT / "02_Splits/"
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

print("=" * 70)
print("R12 — FakeAVCeleb Validation Dataset Recovery")
print("=" * 70)

# ------------------------------------------------------------
# 1. Load frozen validation partition
# ------------------------------------------------------------

assert SPLIT_FILE.exists(), "Original split manifest missing."

splits = pd.read_csv(SPLIT_FILE)

validation = splits[
    splits["split"].astype(str).str.lower().isin(
        ["val", "validation"]
    )
].copy().reset_index(drop=True)

print("\n[1] Original validation partition")
print("Total videos:", len(validation))
print(validation["binary_label"].value_counts().sort_index())

assert len(validation) == 3237
assert validation["relative_path"].is_unique

assert (
    validation["binary_label"].value_counts().to_dict()
    == {0: 72, 1: 3165}
)

assert validation["sha256"].notna().all()

print("Frozen validation partition verified.")

# ------------------------------------------------------------
# 2. Check source identity separation
# ------------------------------------------------------------

train = splits[
    splits["split"].astype(str).str.lower() == "train"
]

test = splits[
    splits["split"].astype(str).str.lower() == "test"
]

source_column = "source_key_metadata"

for frame in [train, validation, test]:
    assert frame[source_column].notna().all()

train_sources = set(train[source_column])
val_sources = set(validation[source_column])
test_sources = set(test[source_column])

print("\n[2] Source identity separation")

print("Train-validation overlap:",
      len(train_sources & val_sources))

print("Validation-test overlap:",
      len(val_sources & test_sources))

assert not (train_sources & val_sources)
assert not (val_sources & test_sources)

# ------------------------------------------------------------
# 3. Restore dataset through original KaggleHub source
# ------------------------------------------------------------

print("\n[3] Restoring FakeAVCeleb v1.2")

try:
    import kagglehub

except ImportError:

    subprocess.run(
        [sys.executable, "-m", "pip", "-q",
         "install", "kagglehub"],
        check=True
    )

    import kagglehub

free_gb = shutil.disk_usage("/content").free / 1024**3

print("Available storage:", round(free_gb, 2), "GB")

dataset_base = Path(
    kagglehub.dataset_download(
        "shreyaty08/fakeavceleb/versions/1"
    )
)

print("Dataset location:", dataset_base)

# ------------------------------------------------------------
# 4. Identify exact dataset root
# ------------------------------------------------------------

print("\n[4] Resolving dataset root")

sample_paths = validation[
    "relative_path"
].head(10).tolist()

candidate_roots = [
    dataset_base,
    dataset_base / "FakeAVCeleb_v1.2",
    dataset_base / "FakeAVCeleb_v1.2" / "FakeAVCeleb_v1.2"
]

candidate_roots.extend(
    p for p in dataset_base.rglob("FakeAVCeleb_v1.2")
    if p.is_dir()
)

candidate_roots = list(dict.fromkeys(candidate_roots))

root_scores = []

for root in candidate_roots:

    count = sum(
        (root / str(rel)).is_file()
        for rel in sample_paths
    )

    root_scores.append((count, root))

    print(root, "|", count, "/", len(sample_paths))

best_count, DATASET_ROOT = max(
    root_scores,
    key=lambda x: x[0]
)

assert best_count == len(sample_paths), (
    "Exact dataset root could not be resolved."
)

print("\nSelected dataset root:", DATASET_ROOT)

# ------------------------------------------------------------
# 5. Verify every validation video
# ------------------------------------------------------------

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(4 * 1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()

print("\n[5] Verifying original validation videos")

records = []

for _, row in tqdm(
    validation.iterrows(),
    total=len(validation),
    desc="Validation integrity audit"
):

    rel = str(row["relative_path"])
    path = DATASET_ROOT / rel

    expected = str(row["sha256"]).strip().lower()

    exists = path.is_file()

    actual = sha256_file(path) if exists else None

    records.append({
        "relative_path": rel,
        "recovered_absolute_path": str(path),
        "binary_label": int(row["binary_label"]),
        "expected_sha256": expected,
        "actual_sha256": actual,
        "file_exists": exists,
        "hash_verified": exists and actual == expected,
        "size_bytes": path.stat().st_size if exists else 0
    })

audit = pd.DataFrame(records)

audit.to_csv(
    RECOVERY / "R12_Validation_Media_Integrity_Audit.csv",
    index=False
)

# ------------------------------------------------------------
# 6. Prepare verified validation manifest
# ------------------------------------------------------------

verified = validation.merge(
    audit[
        [
            "relative_path",
            "recovered_absolute_path",
            "file_exists",
            "hash_verified"
        ]
    ],
    on="relative_path",
    how="left",
    validate="one_to_one"
)

verified.to_csv(
    RECOVERY / "R12_Recovered_Validation_Manifest.csv",
    index=False
)

missing = int((~audit["file_exists"]).sum())

mismatched = int(
    (
        audit["file_exists"]
        & ~audit["hash_verified"]
    ).sum()
)

verified_count = int(audit["hash_verified"].sum())

# ------------------------------------------------------------
# 7. Save recovery evidence
# ------------------------------------------------------------

summary = {
    "dataset_handle": "shreyaty08/fakeavceleb/versions/1",
    "dataset_root": str(DATASET_ROOT),
    "validation_videos_expected": len(validation),
    "validation_videos_verified": verified_count,
    "missing_videos": missing,
    "hash_mismatches": mismatched,
    "authentic_videos": 72,
    "manipulated_videos": 3165,
    "train_validation_source_overlap": len(
        train_sources & val_sources
    ),
    "validation_test_source_overlap": len(
        val_sources & test_sources
    ),
    "all_validation_videos_verified": (
        verified_count == len(validation)
    ),
    "training_performed": False,
    "inference_performed": False,
    "test_predictions_modified": False
}

with open(
    LOGS / "R12_Validation_Recovery_Report.json",
    "w"
) as f:

    json.dump(summary, f, indent=2)

# ------------------------------------------------------------
# 8. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R12 FINAL RECOVERY SUMMARY")
print("=" * 70)

print("Expected validation videos:", len(validation))
print("Verified validation videos:", verified_count)
print("Missing videos:", missing)
print("SHA-256 mismatches:", mismatched)

print("\nVerified videos by class:")

print(
    audit[audit["hash_verified"]]
    .groupby("binary_label")
    .size()
)

print("\nDataset root:", DATASET_ROOT)

print("\nSaved files:")
print(RECOVERY / "R12_Validation_Media_Integrity_Audit.csv")
print(RECOVERY / "R12_Recovered_Validation_Manifest.csv")
print(LOGS / "R12_Validation_Recovery_Report.json")

assert verified_count == 3237, (
    "Validation recovery incomplete. "
    "Inspect the saved audit before inference."
)

print("\nR12 COMPLETED SUCCESSFULLY")
print("All validation videos verified.")
print("No model training performed.")
print("Original experimental results preserved.")