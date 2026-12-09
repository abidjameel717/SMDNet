# ============================================================
# R13B-Fix — Historical Inference Discrepancy Diagnosis
# ============================================================

import json
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
LOGS = REVISION / "Logs"

print("=" * 70)
print("R13B-Fix — Historical Prediction Diagnosis")
print("=" * 70)

# ------------------------------------------------------------
# 1. Compare individual historical predictions
# ------------------------------------------------------------

smoke = pd.read_csv(
    REVISION / "Predictions/R13B_Smoke_Test_Predictions.csv"
)

specs = {
    "Full_SSL": (
        "smdnet_v2_full_validation_predictions.csv",
        "probability_manipulated"
    ),
    "NoSSL": (
        "smdnet_v2_nossl_validation_predictions.csv",
        "nossl_probability"
    )
}

comparisons = []

for model, (filename, probability_col) in specs.items():

    historical = pd.read_csv(
        PROJECT / "05_Predictions" / filename
    )

    print("\nMODEL:", model)
    print("Historical columns:", historical.columns.tolist())

    historical["rel"] = historical[
        NS["find_col"](
            historical,
            ["relative_path", "video_path", "path"]
        )
    ].map(NS["to_relative"])

    merged = smoke.merge(
        historical[["rel", probability_col]],
        on="rel",
        validate="one_to_one"
    )

    assert len(merged) == 8

    merged["model"] = model

    merged["historical_probability"] = merged[probability_col]

    merged["current_probability"] = merged[
        f"{model}_original"
    ]

    merged["absolute_difference"] = np.abs(
        merged["current_probability"]
        - merged["historical_probability"]
    )

    threshold = NS["THRESHOLDS"][model]

    merged["historical_decision"] = (
        merged["historical_probability"] >= threshold
    ).astype(int)

    merged["current_decision"] = (
        merged["current_probability"] >= threshold
    ).astype(int)

    merged["decision_changed"] = (
        merged["historical_decision"]
        != merged["current_decision"]
    )

    columns = [
        "model",
        "rel",
        "label",
        "historical_probability",
        "current_probability",
        "absolute_difference",
        "historical_decision",
        "current_decision",
        "decision_changed"
    ]

    comparisons.append(merged[columns])

    print(
        merged[
            [
                "label",
                "historical_probability",
                "current_probability",
                "absolute_difference",
                "decision_changed"
            ]
        ].round(8).to_string(index=False)
    )

comparison = pd.concat(
    comparisons,
    ignore_index=True
)

comparison.to_csv(
    LOGS / "R13B_Fix_Prediction_Discrepancies.csv",
    index=False
)

# ------------------------------------------------------------
# 2. Locate historical validation inference code
# ------------------------------------------------------------

notebook = NS["NOTEBOOK"]

print("\nOriginal notebook:", notebook)

nb = json.loads(
    notebook.read_text(encoding="utf-8")
)

code_cells = [
    "".join(cell.get("source", []))
    for cell in nb["cells"]
    if cell.get("cell_type") == "code"
]

targets = [
    "smdnet_v2_full_validation_predictions.csv",
    "smdnet_v2_nossl_validation_predictions.csv"
]

matched_cells = set()

for target in targets:

    print("\nSearching:", target)

    for index, source in enumerate(code_cells):

        if target in source:

            matched_cells.add(index)

            print(
                "Matching code cell:",
                index,
                "| Lines:",
                len(source.splitlines())
            )

# ------------------------------------------------------------
# 3. Extract relevant inference implementation
# ------------------------------------------------------------

keywords = [
    "window",
    "autocast",
    "inference_mode",
    "sigmoid",
    "duration",
    "decode_visual",
    "decode_audio",
    "preprocess",
    "model.eval",
    "load_state_dict",
    "checkpoint",
    "probability_manipulated",
    "nossl_probability",
    "validation_predictions",
    "DataLoader",
    "batch_size"
]

output = []

for index in sorted(matched_cells):

    source = code_cells[index]
    lines = source.splitlines()

    print("\n" + "=" * 70)
    print("NOTEBOOK CODE CELL", index)
    print("=" * 70)

    selected = set()

    for i, line in enumerate(lines):

        if any(
            key.lower() in line.lower()
            for key in keywords
        ):

            selected.update(
                range(
                    max(0, i - 2),
                    min(len(lines), i + 3)
                )
            )

    for i in sorted(selected):

        text = f"{i + 1:04d}: {lines[i]}"

        print(text)

        output.append({
            "code_cell": index,
            "line": i + 1,
            "source": lines[i]
        })

pd.DataFrame(output).to_csv(
    LOGS / "R13B_Fix_Historical_Code_Context.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Locate previous numerical reproduction audits
# ------------------------------------------------------------

audit_dir = (
    PROJECT / "10_Codec_Normalization_Experiment/Logs"
)

audit_names = [
    "Cell51_Final_Reproducibility_Audit.json",
    "Cell52_Final_Mixed_Precision_Audit.json",
    "Cell53_Final_AMP_Robustness_Audit.json"
]

for name in audit_names:

    path = audit_dir / name

    if path.exists():

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)

        print(path.read_text())

# ------------------------------------------------------------
# 5. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R13B-Fix FINAL SUMMARY")
print("=" * 70)

print(
    comparison.groupby("model").agg(
        mean_difference=("absolute_difference", "mean"),
        max_difference=("absolute_difference", "max"),
        changed_decisions=("decision_changed", "sum")
    )
)

print("\nMatching historical code cells:",
      sorted(matched_cells))

print("\nDiagnosis files saved.")
print("No new inference performed.")
print("No retraining performed.")
print("Original results preserved.")