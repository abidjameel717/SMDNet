# ============================================================
# R12-Resume — Restore and Verify Validation Media
# ============================================================

import kagglehub
import hashlib
import json
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"

MANIFEST = (
    REVISION / "Recovery/"
    "R12_Recovered_Validation_Manifest.csv"
)

REPORT = (
    REVISION / "Logs/"
    "R12_Validation_Recovery_Report.json"
)

signature = json.loads(
    (REVISION / "Logs/R13C_Run_Signature.json").read_text()
)

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()

assert sha256_file(MANIFEST) == (
    signature["validation_manifest_sha256"]
), "Original manifest has changed."

validation = pd.read_csv(MANIFEST)

assert len(validation) == 3237

print("=" * 70)
print("R12-Resume — Validation Dataset Recovery")
print("=" * 70)

report = json.loads(REPORT.read_text())

DATA_ROOT = Path(report["dataset_root"])

if not DATA_ROOT.is_dir():

    print("\nRestoring FakeAVCeleb dataset...")

    downloaded = Path(
        kagglehub.dataset_download(
            "shreyaty08/fakeavceleb/versions/1"
        )
    )

    DATA_ROOT = (
        downloaded /
        "FakeAVCeleb_v1.2" /
        "FakeAVCeleb_v1.2"
    )

else:
    print("\nExisting dataset found.")

assert DATA_ROOT.is_dir(), "Dataset directory missing."

print("Dataset root:", DATA_ROOT)

categories = [
    "RealVideo-RealAudio",
    "RealVideo-FakeAudio",
    "FakeVideo-RealAudio",
    "FakeVideo-FakeAudio"
]

def relative_path(path):

    path = str(path).replace("\\", "/")

    for category in categories:
        index = path.find(category + "/")

        if index >= 0:
            return path[index:]

    raise ValueError(f"Invalid path: {path}")

def verify_video(row):

    rel = relative_path(row["relative_path"])
    path = DATA_ROOT / rel

    exists = path.is_file()

    verified = (
        exists and
        sha256_file(path) == str(row["sha256"]).lower()
    )

    return {
        "rel": rel,
        "exists": exists,
        "hash_verified": verified
    }

print("\nVerifying all validation videos...")

with ThreadPoolExecutor(max_workers=4) as executor:

    results = list(
        executor.map(
            verify_video,
            validation.to_dict("records")
        )
    )

audit = pd.DataFrame(results)

print("\nExpected videos:", len(validation))
print("Available videos:", int(audit["exists"].sum()))
print("Verified hashes:", int(audit["hash_verified"].sum()))
print("Missing videos:", int((~audit["exists"]).sum()))
print("Hash mismatches:",
      int((audit["exists"] & ~audit["hash_verified"]).sum()))

assert audit["exists"].all()
assert audit["hash_verified"].all()

audit.to_csv(
    REVISION / "Recovery/R12_Resume_Integrity_Audit.csv",
    index=False
)

resume_report = {
    "dataset_root": str(DATA_ROOT),
    "expected_videos": 3237,
    "verified_videos": int(audit["hash_verified"].sum()),
    "original_manifest_preserved": True,
    "training_performed": False
}

(REVISION / "Logs/R12_Resume_Report.json").write_text(
    json.dumps(resume_report, indent=2)
)

print("\nOriginal manifest preserved.")
print("Saved predictions preserved.")
print("R12-RESUME COMPLETED SUCCESSFULLY")