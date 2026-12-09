# ============================================================
# R13C-CORRECTED — Full Re-encoded Validation Inference
# Original Frozen Models | Resumable | No Training
# ============================================================

import json
import time
import hashlib
import os
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np
import torch

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
RECOVERY = REVISION / "Recovery"
PREDICTIONS = REVISION / "Predictions"
LOGS = REVISION / "Logs"
CODE = REVISION / "Code"

PROGRESS = PREDICTIONS / "R13C_Validation_Normalized_Progress.csv"

FINAL = PREDICTIONS / "R13C_Validation_Normalized_Predictions.csv"

SIGNATURE = LOGS / "R13C_Run_Signature.json"

BATCH = 24
WORKERS = max(2, os.cpu_count() or 2)

print("=" * 70)
print("R13C-CORRECTED — Full Re-encoded Validation Inference")
print("=" * 70)

# ------------------------------------------------------------
# 1. Verify runtime and previous smoke test
# ------------------------------------------------------------

assert torch.cuda.is_available(), "GPU unavailable."

assert "NS" in globals(), (
    "Original model namespace missing. Rerun R13B first."
)

assert "models" in NS
assert "normalize" in NS
assert "infer" in NS

smoke_report = json.loads(
    (LOGS / "R13B_Smoke_Test_Report.json").read_text()
)

assert smoke_report["successful"] == 8
assert smoke_report["failed"] == 0

print("GPU:", torch.cuda.get_device_name(0))
print("Original models available:", list(NS["models"]))

# ------------------------------------------------------------
# 2. Load verified validation cohort
# ------------------------------------------------------------

validation = pd.read_csv(
    RECOVERY / "R12_Recovered_Validation_Manifest.csv"
)

assert len(validation) == 3237
assert validation["hash_verified"].all()

validation["rel"] = validation["relative_path"].map(
    NS["to_relative"]
)

assert validation["rel"].is_unique

assert validation["binary_label"].value_counts().to_dict() == {
    0: 72,
    1: 3165
}

DATA_ROOT = NS["DATA_ROOT"]

assert all(
    (DATA_ROOT / rel).is_file()
    for rel in validation["rel"]
)

valid_paths = set(validation["rel"])

print("\nValidation videos:", len(validation))

# ------------------------------------------------------------
# 3. Verify direct Cell56 inference compatibility
# ------------------------------------------------------------
smoke = pd.read_csv(PREDICTIONS / "R13B_Smoke_Test_Predictions.csv")
assert len(smoke) == 8 and smoke["rel"].is_unique
assert (smoke["status"] == "ok").all()
assert set(smoke["rel"]).issubset(valid_paths)

audit_report = json.loads((LOGS / "R13B_Resume_Compatibility_Report.json").read_text())
assert audit_report["audit_videos"] == 8
assert audit_report["strict_reproduction_pass"] is True
assert audit_report["operational_compatibility_pass"] is True
for key in ["model_training_performed", "threshold_selection_performed", "test_predictions_modified"]:
    assert audit_report[key] is False
agreement = audit_report["summary"]
assert len(agreement) == 2
assert {r["model"] for r in agreement} == {"Full_SSL", "NoSSL"}
assert all(r["videos"] == 8 and r["maximum_absolute_difference"] <= 0.0001 and r["changed_decisions"] == 0 for r in agreement)
pd.DataFrame(agreement).to_csv(LOGS / "R13C_Resume_Cell56_Inference_Agreement.csv", index=False)
print("\nDirect Cell56 compatibility verified")
print(pd.DataFrame(agreement).to_string(index=False))
print("\nSTRICT NUMERICAL REPRODUCTION PASSED")
print("Proceeding with full validation inference.")

# ------------------------------------------------------------
# 4. Record reproducibility signature
# ------------------------------------------------------------

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()

checkpoint_hashes = {
    name: sha256_file(path)
    for name, path in NS["CHECKPOINTS"].items()
}

assert checkpoint_hashes == {
    "Full_SSL":
        "e69942250dc0587f8ef7a42ded6c70abe6ca2b38a4eb1b41faf3cf969c0ca1c6",
    "NoSSL":
        "145a4da9d416f6bbf731fc71f2747a8af36d3de139364b704b687e5515e2722a"
}

signature = {
    "partition": "validation",
    "videos": 3237,
    "source_sha256": sha256_file(
        CODE / "Original_Cell56.py"
    ),
    "notebook_sha256": sha256_file(NS["NOTEBOOK"]),
    "validation_manifest_sha256": sha256_file(
        RECOVERY / "R12_Recovered_Validation_Manifest.csv"
    ),
    "checkpoint_hashes": checkpoint_hashes,
    "torch_version": str(torch.__version__),
    "cuda_version": str(torch.version.cuda),
    "gpu": torch.cuda.get_device_name(0),
    "opencv_version": NS["cv2"].__version__,
    "torchaudio_version": NS["torchaudio"].__version__,
    "ffmpeg_version": subprocess.check_output(
        ["ffmpeg", "-version"], text=True
    ).splitlines()[0],
    "windows": 5,
    "window_seconds": 0.8,
    "encoding": "H264_CRF18_AAC_16kHz_mono",
    "training_performed": False
}

if SIGNATURE.exists():

    previous_signature = json.loads(
        SIGNATURE.read_text()
    )

    assert previous_signature == signature, (
        "Run signature changed. Do not mix incompatible runs."
    )

else:

    assert not PROGRESS.exists(), (
        "Existing progress has no verified run signature."
    )

    SIGNATURE.write_text(
        json.dumps(signature, indent=2)
    )

# ------------------------------------------------------------
# 5. Recover existing progress and smoke-test predictions
# ------------------------------------------------------------

columns = [
    "rel",
    "status",
    "Full_SSL_normalized",
    "NoSSL_normalized",
    "error"
]

assert PROGRESS.exists(), "Saved progress missing; do not restart from zero."
if PROGRESS.exists():

    existing = pd.read_csv(PROGRESS)
    assert (existing["status"] == "ok").sum() >= 2144, "Saved progress is older than expected."

    assert existing["rel"].is_unique
    assert set(existing["rel"]).issubset(valid_paths)

    existing = existing[
        existing["status"] == "ok"
    ].copy()

else:

    existing = pd.DataFrame(columns=columns)

seed = smoke[
    [
        "rel",
        "status",
        "Full_SSL_normalized",
        "NoSSL_normalized"
    ]
].copy()

seed["error"] = ""

existing = pd.concat(
    [existing, seed],
    ignore_index=True
).drop_duplicates("rel", keep="first")

score_cols = [
    "Full_SSL_normalized",
    "NoSSL_normalized"
]

assert np.isfinite(existing[score_cols].astype(float)).all().all()
assert existing[score_cols].astype(float).ge(0).all().all()
assert existing[score_cols].astype(float).le(1).all().all()

records = existing.to_dict("records")

done = set(existing["rel"])

todo = [
    rel for rel in validation["rel"]
    if rel not in done
]

print("\nPreviously successful:", len(done))
print("Remaining:", len(todo))
print("Encoding workers:", WORKERS)
print("Batch size:", BATCH)

# ------------------------------------------------------------
# 6. Save progress safely
# ------------------------------------------------------------

def save_progress():

    frame = pd.DataFrame(records)

    frame = frame.drop_duplicates(
        "rel", keep="last"
    )

    temporary = PROGRESS.with_suffix(".tmp")

    frame.to_csv(temporary, index=False)

    temporary.replace(PROGRESS)

save_progress()

# ------------------------------------------------------------
# 7. Safe wrapper around original encoding
# ------------------------------------------------------------

def safe_normalize(rel):

    try:

        cached = NS["LOCAL_NORM"] / (hashlib.md5(rel.encode()).hexdigest() + ".mp4")
        cached.unlink(missing_ok=True)
        return NS["normalize"](rel)

    except Exception as e:

        return rel, None, None, repr(e)

# ------------------------------------------------------------
# 8. Full validation inference
# ------------------------------------------------------------

start_time = time.time()
processed = 0
successful = len(done)
failures = 0

decoder_before = dict(NS["DECODER_STATS"])

for b in range(0, len(todo), BATCH):

    chunk = todo[b:b + BATCH]

    with ThreadPoolExecutor(
        max_workers=WORKERS
    ) as executor:

        prepared = list(
            executor.map(safe_normalize, chunk)
        )

    for rel, dst, starts, error in prepared:

        try:

            if error:

                raise RuntimeError(error)

            before = NS["DECODER_STATS"].get("complete_failure", 0)
            probs = NS["infer"](dst, starts)
            assert NS["DECODER_STATS"].get("complete_failure", 0) == before, "Complete decoder failure"

            assert all(
                np.isfinite(p) and 0 <= p <= 1
                for p in probs.values()
            )

            records.append({
                "rel": rel,
                "status": "ok",
                "Full_SSL_normalized": probs["Full_SSL"],
                "NoSSL_normalized": probs["NoSSL"],
                "error": ""
            })

            successful += 1

        except Exception as e:

            records.append({
                "rel": rel,
                "status": "failed",
                "Full_SSL_normalized": np.nan,
                "NoSSL_normalized": np.nan,
                "error": repr(e)
            })

            failures += 1

            print("FAILED:", rel, repr(e)[:200])

        finally:

            if dst is not None:

                dst.unlink(missing_ok=True)

        processed += 1

    # Persistent progress after every batch.
    save_progress()

    elapsed = time.time() - start_time

    rate = elapsed / max(processed, 1)

    remaining = len(todo) - processed

    eta_minutes = remaining * rate / 60

    print(
        f"Successful: {successful}/3237 | "
        f"Failed: {failures} | "
        f"{rate:.2f} s/video | "
        f"ETA: {eta_minutes:.1f} min",
        flush=True
    )

# ------------------------------------------------------------
# 9. Final completeness and integrity checks
# ------------------------------------------------------------

results = pd.read_csv(PROGRESS)

assert results["rel"].is_unique

failed = results[results["status"] != "ok"]

successful_results = results[
    results["status"] == "ok"
].copy()

failed.to_csv(
    LOGS / "R13C_Failed_Validation_Videos.csv",
    index=False
)

paired = validation[
    [
        "rel",
        "binary_label",
        "source_key_metadata",
        "category_inventory"
    ]
].merge(
    successful_results,
    on="rel",
    how="inner",
    validate="one_to_one"
)

paired = paired.rename(
    columns={"binary_label": "label"}
)

complete = (
    len(paired) == 3237
    and set(paired["rel"]) == valid_paths
    and len(failed) == 0
)

decoder_delta = {
    key: int(value - decoder_before.get(key, 0))
    for key, value in NS["DECODER_STATS"].items()
}

summary = {
    "expected_videos": 3237,
    "successful_videos": len(paired),
    "failed_videos": len(failed),
    "complete": complete,
    "authentic_videos": int((paired["label"] == 0).sum()),
    "manipulated_videos": int((paired["label"] == 1).sum()),
    "runtime_minutes_this_session":
        (time.time() - start_time) / 60,
    "decoder_statistics_this_session": decoder_delta,
    "cell56_normalized_inference_agreement": agreement,
    "training_performed": False,
    "threshold_selection_performed": False,
    "test_predictions_modified": False
}

(LOGS / "R13C_Validation_Inference_Report.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n" + "=" * 70)
print("R13C FINAL SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=2))

assert complete, (
    "Incomplete inference. Rerun R13C to retry failed videos."
)

assert paired["label"].value_counts().to_dict() == {
    0: 72,
    1: 3165
}

assert np.isfinite(paired[score_cols]).all().all()

paired.to_csv(FINAL, index=False)

print("\nNormalized score summary:")

print(
    paired.groupby("label")[score_cols]
    .agg(["count", "mean", "median", "std"])
    .round(6)
)

print("\nFinal predictions saved:", FINAL)

print("\nR13C COMPLETED SUCCESSFULLY")
print("All 3237 validation videos evaluated.")
print("No model retraining performed.")
print("No thresholds selected.")
print("Original test results preserved.")