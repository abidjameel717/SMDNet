# ============================================================
# R13B-Verify — Direct Cell56 Compatibility Audit
# ============================================================

import json
import time
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
LOGS = REVISION / "Logs"

assert "NS" in globals(), "Run R13B-Resume first."

assert set(NS["models"]) == {"Full_SSL", "NoSSL"}

print("=" * 70)
print("R13B-Verify — Direct Cell56 Compatibility Audit")
print("=" * 70)

start_time = time.time()

archive = pd.read_csv(
    PROJECT /
    "12_Full_Test_Codec_Normalization/Tables/"
    "Cell56_paired_video_predictions.csv"
)

assert len(archive) == 3174

archive["rel"] = archive["rel"].map(NS["to_relative"])

assert archive["rel"].is_unique

print("Archived test predictions:", len(archive))

# Same label-stratified audit sampling
sample = pd.concat([
    archive[archive["label"] == 0].sample(
        n=2, random_state=42
    ),
    archive[archive["label"] == 1].sample(
        n=6, random_state=42
    )
], ignore_index=True)

print("\nAudit cohort:")
print(sample["label"].value_counts().sort_index())

thresholds = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

records = []
decoder_before = dict(NS["DECODER_STATS"])

for i, row in sample.iterrows():

    rel = row["rel"]

    assert (NS["DATA_ROOT"] / rel).is_file()

    dst = NS["LOCAL_NORM"] / (
        hashlib.md5(rel.encode()).hexdigest() + ".mp4"
    )

    # Avoid reusing incomplete cached media.
    dst.unlink(missing_ok=True)

    try:

        _, dst, starts, error = NS["normalize"](rel)

        assert error is None, error
        assert dst is not None

        before = NS["DECODER_STATS"].get(
            "complete_failure", 0
        )

        probs = NS["infer"](dst, starts)

        assert NS["DECODER_STATS"].get(
            "complete_failure", 0
        ) == before, "Complete decoder failure."

        for model in ["Full_SSL", "NoSSL"]:

            archived = float(row[f"{model}_normalized"])
            current = float(probs[model])

            assert np.isfinite(current)
            assert 0 <= current <= 1

            difference = abs(current - archived)

            changed = (
                (archived >= thresholds[model]) !=
                (current >= thresholds[model])
            )

            records.append({
                "rel": rel,
                "label": int(row["label"]),
                "model": model,
                "archived_probability": archived,
                "current_probability": current,
                "absolute_difference": difference,
                "changed_decision": bool(changed)
            })

            print(
                f"Video {i+1}/8 | {model} | "
                f"Archived: {archived:.8f} | "
                f"Current: {current:.8f} | "
                f"Difference: {difference:.8f}"
            )

    finally:

        if dst is not None:
            dst.unlink(missing_ok=True)

details = pd.DataFrame(records)

assert len(details) == 16

summary = []

for model, group in details.groupby("model"):

    maximum = float(group["absolute_difference"].max())
    changed = int(group["changed_decision"].sum())

    summary.append({
        "model": model,
        "videos": len(group),
        "mean_absolute_difference":
            float(group["absolute_difference"].mean()),
        "maximum_absolute_difference": maximum,
        "changed_decisions": changed,
        "within_1e4": maximum <= 0.0001,
        "within_001": maximum <= 0.01,
        "classification_agreement":
            1.0 - changed / len(group)
    })

strict_pass = all(
    r["within_1e4"] and r["changed_decisions"] == 0
    for r in summary
)

operational_pass = all(
    r["within_001"] and r["changed_decisions"] == 0
    for r in summary
)

report = {
    "audit_videos": 8,
    "strict_reproduction_pass": strict_pass,
    "operational_compatibility_pass": operational_pass,
    "summary": summary,
    "runtime_seconds": time.time() - start_time,
    "decoder_statistics": {
        k: int(v - decoder_before.get(k, 0))
        for k, v in NS["DECODER_STATS"].items()
    },
    "model_training_performed": False,
    "threshold_selection_performed": False,
    "test_predictions_modified": False
}

details.to_csv(
    LOGS / "R13B_Resume_Detailed_Audit.csv",
    index=False
)

pd.DataFrame(summary).to_csv(
    LOGS / "R13B_Resume_Agreement.csv",
    index=False
)

(LOGS / "R13B_Resume_Compatibility_Report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("R13B-VERIFY RESUME SUMMARY")
print("=" * 70)

print(pd.DataFrame(summary).to_string(index=False))

print("\nStrict numerical reproduction:", strict_pass)
print("Operational compatibility:", operational_pass)

print("Runtime:", round(time.time()-start_time, 2), "seconds")

assert strict_pass, "Numerical compatibility failed."

print("\nSTRICT REPRODUCTION PASSED")
print("Ready to resume remaining validation inference.")