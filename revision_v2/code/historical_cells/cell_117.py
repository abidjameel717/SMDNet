# ============================================================
# R13B — Original Model Restoration and Inference Smoke Test
# ============================================================

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
CODE = REVISION / "Code"
LOGS = REVISION / "Logs"
RECOVERY = REVISION / "Recovery"
PREDICTIONS = REVISION / "Predictions"

for folder in [CODE, LOGS, PREDICTIONS]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("R13B — Original Model and Inference Smoke Test")
print("=" * 70)

# ------------------------------------------------------------
# 1. Verify recovered Cell56 source
# ------------------------------------------------------------

source_file = CODE / "Original_Cell56.py"

assert source_file.exists()

source_bytes = source_file.read_bytes()

source_hash = hashlib.sha256(source_bytes).hexdigest()

assert source_hash == (
    "3a0c4dc14a3c91d41b0cbc716b005db192"
    "047c6f71db6f3517665715a92fdcbe"
)

lines = source_bytes.decode("utf-8").splitlines()

print("\n[1] Original Cell56 source verified")

# ------------------------------------------------------------
# 2. Restore original imports and model definitions
# ------------------------------------------------------------

# Isolated namespace to avoid conflicts with earlier cells.
NS = {"__name__": "__main__"}

def execute_original(start, end):

    code = "\n".join(lines[start - 1:end])

    exec(
        compile(
            code,
            f"Original_Cell56_lines_{start}_{end}",
            "exec"
        ),
        NS
    )

# Original imports.
execute_original(21, 34)

# Original warnings configuration.
execute_original(36, 37)

# Original project and split paths.
execute_original(40, 42)

# Original GPU configuration.
execute_original(51, 53)

# Original categories, thresholds and checkpoint paths.
execute_original(55, 63)

# Original utility functions.
execute_original(65, 78)

print("\n[2] Loading original model architecture")

# Original notebook definitions and preprocessing.
# Includes strict checkpoint loading.
execute_original(103, 143)

print("\nBoth original models loaded successfully.")

# ------------------------------------------------------------
# 3. Configure independent validation experiment
# ------------------------------------------------------------

validation = pd.read_csv(
    RECOVERY / "R12_Recovered_Validation_Manifest.csv"
)

assert len(validation) == 3237
assert validation["relative_path"].is_unique
assert validation["hash_verified"].all()

validation["rel"] = validation["relative_path"].map(
    NS["to_relative"]
)

assert validation["rel"].is_unique

recovery_report = json.loads(
    (LOGS / "R12_Validation_Recovery_Report.json")
    .read_text()
)

DATA_ROOT = Path(recovery_report["dataset_root"])

assert DATA_ROOT.is_dir()

LOCAL_NORM = Path("/content/R13_validation_normalized")
LOCAL_NORM.mkdir(exist_ok=True)

NS["DATA_ROOT"] = DATA_ROOT
NS["LOCAL_NORM"] = LOCAL_NORM

assert all(
    (DATA_ROOT / rel).is_file()
    for rel in validation["rel"]
)

print("\n[3] Verified validation videos:", len(validation))

# ------------------------------------------------------------
# 4. Restore original encoding and inference functions
# ------------------------------------------------------------

execute_original(171, 216)

print("\n[4] Original encoding and inference functions restored")

# ------------------------------------------------------------
# 5. Select eight validation videos
# ------------------------------------------------------------

smoke = pd.concat([

    validation[
        validation["binary_label"] == 0
    ].sample(n=2, random_state=42),

    validation[
        validation["binary_label"] == 1
    ].sample(n=6, random_state=42)

], ignore_index=True)

print("\n[5] Smoke-test cohort")
print(smoke["binary_label"].value_counts().sort_index())

# ------------------------------------------------------------
# 6. Original and normalized inference
# ------------------------------------------------------------

records = []
start_time = time.time()

for i, row in smoke.iterrows():

    rel = row["rel"]
    original = DATA_ROOT / rel

    print(f"\nVideo {i + 1}/{len(smoke)}")
    print("Label:", int(row["binary_label"]))

    dst = None

    try:

        # Original Cell56 re-encoding.
        _, dst, starts, error = NS["normalize"](rel)

        if error:
            raise RuntimeError(error)

        # Identical temporal windows for both conditions.
        original_probs = NS["infer"](original, starts)
        normalized_probs = NS["infer"](dst, starts)

        record = {
            "rel": rel,
            "label": int(row["binary_label"]),
            "status": "ok",
            "Full_SSL_original":
                original_probs["Full_SSL"],
            "Full_SSL_normalized":
                normalized_probs["Full_SSL"],
            "NoSSL_original":
                original_probs["NoSSL"],
            "NoSSL_normalized":
                normalized_probs["NoSSL"]
        }

        for model in ["Full_SSL", "NoSSL"]:

            print(
                model,
                "| Original:",
                round(original_probs[model], 6),
                "| Normalized:",
                round(normalized_probs[model], 6)
            )

        records.append(record)

    except Exception as e:

        records.append({
            "rel": rel,
            "label": int(row["binary_label"]),
            "status": "failed",
            "error": repr(e)
        })

        print("ERROR:", repr(e))

    finally:

        if dst is not None:
            dst.unlink(missing_ok=True)

# ------------------------------------------------------------
# 7. Save smoke-test results
# ------------------------------------------------------------

results = pd.DataFrame(records)

results.to_csv(
    PREDICTIONS / "R13B_Smoke_Test_Predictions.csv",
    index=False
)

successful = int((results["status"] == "ok").sum())

elapsed = time.time() - start_time

report = {
    "source_sha256": source_hash,
    "validation_cohort": len(validation),
    "smoke_test_videos": len(smoke),
    "successful": successful,
    "failed": len(smoke) - successful,
    "elapsed_seconds": elapsed,
    "decoder_statistics": NS["DECODER_STATS"],
    "model_training_performed": False,
    "threshold_selection_performed": False,
    "test_predictions_modified": False
}

(LOGS / "R13B_Smoke_Test_Report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("R13B FINAL SUMMARY")
print("=" * 70)

print(results.drop(columns=["rel"]).to_string(index=False))

print("\nSuccessful:", successful, "/", len(smoke))
print("Failed:", len(smoke) - successful)
print("Runtime:", round(elapsed, 2), "seconds")
print("Decoder statistics:", NS["DECODER_STATS"])

assert successful == len(smoke), (
    "Smoke test failed. Inspect errors before full inference."
)

print("\nR13B COMPLETED SUCCESSFULLY")
print("No retraining performed.")
print("No thresholds selected.")
print("Original experimental results preserved.")