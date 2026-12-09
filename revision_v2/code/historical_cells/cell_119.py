# ============================================================
# R13B-Verify — Direct Cell56 Compatibility Audit
# ============================================================

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
LOGS = REVISION / "Logs"

print("=" * 70)
print("R13B-Verify — Direct Cell56 Compatibility Audit")
print("=" * 70)

assert "NS" in globals(), "Rerun R13B first."

# ------------------------------------------------------------
# 1. Load archived Cell56 predictions
# ------------------------------------------------------------

archive = pd.read_csv(
    PROJECT /
    "12_Full_Test_Codec_Normalization/Tables/"
    "Cell56_paired_video_predictions.csv"
)

assert len(archive) == 3174

archive["rel"] = archive["rel"].map(NS["to_relative"])

assert archive["rel"].is_unique

models = ["Full_SSL", "NoSSL"]

for model in models:
    assert archive[f"{model}_normalized"].notna().all()

print("Archived test predictions:", len(archive))

# ------------------------------------------------------------
# 2. Select fixed reproducibility audit cohort
# ------------------------------------------------------------

# Sampling does not use prediction scores.

audit = pd.concat([
    archive[archive["label"] == 0].sample(
        n=2, random_state=42
    ),
    archive[archive["label"] == 1].sample(
        n=6, random_state=42
    )
], ignore_index=True)

assert len(audit) == 8

print("\nAudit cohort:")
print(audit["label"].value_counts().sort_index())

# ------------------------------------------------------------
# 3. Verify original media availability
# ------------------------------------------------------------

DATA_ROOT = NS["DATA_ROOT"]

assert all(
    (DATA_ROOT / rel).is_file()
    for rel in audit["rel"]
)

# ------------------------------------------------------------
# 4. Reproduce original normalized inference
# ------------------------------------------------------------

records = []
start_time = time.time()

for i, row in audit.iterrows():

    rel = row["rel"]
    dst = None

    try:

        _, dst, starts, error = NS["normalize"](rel)

        if error:
            raise RuntimeError(error)

        probs = NS["infer"](dst, starts)

        for model in models:

            archived = float(
                row[f"{model}_normalized"]
            )

            current = float(probs[model])

            assert np.isfinite(current)
            assert 0 <= current <= 1

            threshold = NS["THRESHOLDS"][model]

            records.append({
                "rel": rel,
                "model": model,
                "label": int(row["label"]),
                "archived_probability": archived,
                "current_probability": current,
                "absolute_difference":
                    abs(current - archived),
                "decision_changed":
                    (current >= threshold) !=
                    (archived >= threshold)
            })

            print(
                f"Video {i+1}/8 | {model} | "
                f"Archived: {archived:.8f} | "
                f"Current: {current:.8f} | "
                f"Difference: {abs(current-archived):.8f}"
            )

    finally:

        if dst is not None:
            dst.unlink(missing_ok=True)

# ------------------------------------------------------------
# 5. Numerical agreement
# ------------------------------------------------------------

results = pd.DataFrame(records)

assert len(results) == 16

summary = results.groupby("model").agg(
    videos=("rel", "count"),
    mean_absolute_difference=(
        "absolute_difference", "mean"
    ),
    maximum_absolute_difference=(
        "absolute_difference", "max"
    ),
    changed_decisions=("decision_changed", "sum")
).reset_index()

summary["within_1e4"] = (
    summary["maximum_absolute_difference"] <= 0.0001
)

summary["within_001"] = (
    summary["maximum_absolute_difference"] <= 0.01
)

summary["classification_agreement"] = (
    1 - summary["changed_decisions"] / summary["videos"]
)

# ------------------------------------------------------------
# 6. Save reproducibility evidence
# ------------------------------------------------------------

results.to_csv(
    LOGS / "R13B_Verify_Cell56_Detailed_Audit.csv",
    index=False
)

summary.to_csv(
    LOGS / "R13B_Verify_Cell56_Agreement.csv",
    index=False
)

strict_pass = bool(summary["within_1e4"].all())

operational_pass = bool(
    summary["within_001"].all()
    and (summary["changed_decisions"] == 0).all()
)

report = {
    "reference": "Archived Cell56 normalized test predictions",
    "audit_videos": 8,
    "sampling_seed": 42,
    "strict_tolerance": 0.0001,
    "operational_tolerance": 0.01,
    "strict_reproduction_pass": strict_pass,
    "operational_compatibility_pass": operational_pass,
    "runtime_seconds": time.time() - start_time,
    "model_training_performed": False,
    "threshold_selection_performed": False,
    "test_predictions_modified": False,
    "summary": json.loads(
        summary.to_json(orient="records")
    )
}

(LOGS / "R13B_Verify_Cell56_Report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("R13B-Verify FINAL SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nStrict numerical reproduction:", strict_pass)
print("Operational compatibility:", operational_pass)

print(
    "Runtime:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nNo model retraining performed.")
print("No threshold selection performed.")
print("Original results preserved.")

if strict_pass and operational_pass:

    print("\nSTRICT REPRODUCTION PASSED")

elif operational_pass:

    print("\nOPERATIONAL COMPATIBILITY PASSED")
    print("Strict numerical reproduction not established.")

else:

    print("\nCOMPATIBILITY NOT ESTABLISHED")
    print("Inspect discrepancies before full inference.")