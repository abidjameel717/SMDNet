# =============================================================================
# CELL 54 — ROBUSTNESS COHORT SELECTION-BIAS AUDIT
# SMD-Net V2 | Scientific Reports
#
# Checks:
# 1. Frozen 48-video selection against full test metadata
# 2. Whether selection is reproducible from original Cell 45 code
# 3. Existing-file priority versus random sampling
# 4. Whether selected videos were all correct in frozen predictions
# 5. Selected versus unselected performance by category
# 6. Exact probability of all-correct selection under simple random sampling
#
# NO TRAINING / NO INFERENCE / NO DOWNLOADS / NO MEDIA CHANGES
# =============================================================================

import json
import hashlib
import ast
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from google.colab import drive

print("=" * 90)
print("CELL 54 — ROBUSTNESS COHORT SELECTION-BIAS AUDIT")
print("=" * 90)

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/SMDNet_V2_ScientificReports")
EXP = ROOT / "10_Codec_Normalization_Experiment"
LOGS = EXP / "Logs"
OUT = EXP / "Results" / "Cell54_Selection_Bias_Audit"
TABLES = OUT / "Tables"
REPORTS = OUT / "Reports"

for folder in [OUT, TABLES, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

META = ROOT / "01_Metadata/fakeavceleb_final_clean_cohort.csv"
SELECTION = LOGS / "Cell45_Frozen_Cohort_Selection.csv"
MANIFEST = LOGS / "Cell45_Processing_Manifest.csv"
RECOVERED = ROOT / "08_Representative_Dataset_Samples"

FROZEN = {
    "Full_SSL": (
        ROOT / "05_Predictions/smdnet_v2_final_test_5window_predictions.csv",
        "probability_manipulated",
        0.75732421875
    ),
    "NoSSL": (
        ROOT / "05_Predictions/smdnet_v2_nossl_test_5window_predictions.csv",
        "nossl_probability",
        0.556396484375
    )
}

CATEGORIES = {
    "RVRA": "RealVideo-RealAudio",
    "RVFA": "RealVideo-FakeAudio",
    "FVRA": "FakeVideo-RealAudio",
    "FVFA": "FakeVideo-FakeAudio"
}

SEED = 20261010
N_PER_CATEGORY = 12

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def norm_path(value):
    return str(value).replace("\\", "/").lstrip("./")

def norm_category(value):
    text = str(value).strip().lower()
    for code, folder in CATEGORIES.items():
        if text in (code.lower(), folder.lower()):
            return code
    return None

for path in [META, SELECTION, MANIFEST]:
    if not path.is_file():
        raise FileNotFoundError(path)

print("\nSTEP 1 — LOADING FROZEN DATA")

metadata = pd.read_csv(META)
selection = pd.read_csv(SELECTION)
manifest = pd.read_csv(MANIFEST)

for df in [metadata, selection, manifest]:
    if "relative_path" not in df:
        raise RuntimeError("Missing relative_path.")
    df["relative_path"] = df["relative_path"].map(norm_path)

if len(metadata) != 21476:
    raise RuntimeError("Frozen metadata cohort mismatch.")

test = metadata[
    metadata["split"].astype(str).str.strip().str.lower() == "test"
].copy()

if len(test) != 3174:
    raise RuntimeError("Expected 3174 test videos.")

test["category"] = test["category_inventory"].map(norm_category)

if test["category"].isna().any():
    raise RuntimeError("Unrecognized test category.")

if len(selection) != 48 or len(manifest) != 48:
    raise RuntimeError("Expected 48 selected and processed videos.")

for label, df in [
    ("test", test),
    ("selection", selection),
    ("manifest", manifest)
]:
    if df["relative_path"].duplicated().any():
        raise RuntimeError(f"Duplicate paths: {label}")

selected_set = set(selection["relative_path"])

if selected_set != set(manifest["relative_path"]):
    raise RuntimeError("Selection and manifest do not match.")

if not selected_set.issubset(set(test["relative_path"])):
    raise RuntimeError("Selection contains non-test videos.")

test["selected"] = test["relative_path"].isin(selected_set)

counts = (
    test[test["selected"]]["category"]
    .value_counts()
    .reindex(CATEGORIES, fill_value=0)
)

if not (counts == 12).all():
    raise RuntimeError("Selection is not balanced 12/category.")

if "sha256" in selection.columns:
    lookup = test.set_index("relative_path")["sha256"].astype(str)
    for _, row in selection.iterrows():
        if str(row["sha256"]).lower() != str(
            lookup[row["relative_path"]]
        ).lower():
            raise RuntimeError("Selection checksum mismatch.")

print("Full test:", len(test))
print("Selected:", len(selection))
print("Categories:\n", counts.to_string())

# =============================================================================
# 2. VERIFY ORIGINAL CELL 45 SOURCE
# =============================================================================

print("\nSTEP 2 — VERIFYING ORIGINAL SELECTION CODE")

notebooks = sorted(
    ROOT.rglob("Video_forgery*.ipynb"),
    key=lambda p: (
        p.name != "Video_forgery (1).ipynb",
        -p.stat().st_size
    )
)

if not notebooks:
    raise FileNotFoundError("Original notebook unavailable.")

notebook_path = notebooks[0]
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

code_cells = [
    "".join(cell.get("source", []))
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
]

source = code_cells[81]

required_fragments = [
    "Cell45_Frozen_Cohort_Selection.csv",
    "chosen_existing = existing.head(1)",
    "remaining.sample(",
    "random_state=SEED",
    "N_PER_CATEGORY = 12",
    "SEED = 20261010"
]

missing = [fragment for fragment in required_fragments if fragment not in source]

if missing:
    raise RuntimeError(
        "Original selection procedure differs from expected code: "
        + str(missing)
    )

print("Original Cell 45 procedure confirmed:")
print("  One pre-existing recovered file prioritized per category")
print("  Remaining places sampled with seed 20261010")
print("  No model-correctness filter in the verified selection block")

# =============================================================================
# 3. RECONSTRUCT EXPECTED SELECTION
# =============================================================================

print("\nSTEP 3 — RECONSTRUCTING SELECTION")

reconstructed_parts = []
priority_rows = []
availability_rows = []

for category in CATEGORIES:

    subset = test[test["category"] == category].copy()

    # Mirrors original Cell 45:
    # existing files checked in the representative recovery folder.
    existing_mask = subset["relative_path"].apply(
        lambda rel: (RECOVERED / Path(rel)).is_file()
    )

    existing = subset[existing_mask].sort_values("relative_path")
    chosen_existing = existing.head(1)

    remaining = subset.drop(chosen_existing.index)

    sampled = remaining.sample(
        n=N_PER_CATEGORY - len(chosen_existing),
        random_state=SEED,
        replace=False
    )

    chosen = pd.concat([chosen_existing, sampled])
    reconstructed_parts.append(chosen)

    for rel in chosen_existing["relative_path"]:
        priority_rows.append({
            "category": category,
            "relative_path": rel
        })

    availability_rows.append({
        "category": category,
        "currently_recovered_count": len(existing),
        "priority_file_present_now": len(chosen_existing),
        "recovered_directory_exists": RECOVERED.is_dir()
    })

expected = pd.concat(reconstructed_parts, ignore_index=True)

expected_set = set(expected["relative_path"])

selection_exact_match = expected_set == selected_set

only_actual = sorted(selected_set - expected_set)
only_reconstructed = sorted(expected_set - selected_set)

reconstruction = pd.DataFrame({
    "relative_path": sorted(selected_set | expected_set)
})

reconstruction["in_saved_selection"] = (
    reconstruction["relative_path"].isin(selected_set)
)

reconstruction["in_reconstructed_selection"] = (
    reconstruction["relative_path"].isin(expected_set)
)

reconstruction.to_csv(
    TABLES / "Table_54A_Selection_Reconstruction.csv",
    index=False
)

pd.DataFrame(availability_rows).to_csv(
    TABLES / "Table_54B_Current_File_Availability.csv",
    index=False
)

print("Exact reconstruction:", selection_exact_match)
print("Saved-only videos:", len(only_actual))
print("Reconstructed-only videos:", len(only_reconstructed))

if not selection_exact_match:
    print(
        "NOTE: Reconstruction may differ because the recovered-file "
        "inventory changed after the original selection was frozen, "
        "or because the selection file was restored from an earlier run."
    )

# =============================================================================
# 4. JOIN FROZEN MODEL PREDICTIONS
# =============================================================================

print("\nSTEP 4 — AUDITING MODEL CORRECTNESS")

for name, (path, probability_col, threshold) in FROZEN.items():

    if not path.is_file():
        raise FileNotFoundError(path)

    pred = pd.read_csv(path)

    pred["relative_path"] = pred["relative_path"].map(norm_path)

    if pred["relative_path"].duplicated().any():
        raise RuntimeError(f"Duplicate frozen predictions: {name}")

    lookup = pred.set_index("relative_path")[probability_col]

    test[f"{name}_probability"] = (
        test["relative_path"].map(lookup)
    )

    if test[f"{name}_probability"].isna().any():
        raise RuntimeError(f"Unmatched test predictions: {name}")

    test[f"{name}_prediction"] = (
        test[f"{name}_probability"] >= threshold
    ).astype(int)

test["binary_label"] = (
    test["category"] != "RVRA"
).astype(int)

for name in FROZEN:
    test[f"{name}_correct"] = (
        test[f"{name}_prediction"] == test["binary_label"]
    )

test["both_correct"] = (
    test["Full_SSL_correct"] & test["NoSSL_correct"]
)

test.to_csv(
    TABLES / "Table_54C_Full_Test_Selection_Audit.csv",
    index=False
)

# =============================================================================
# 5. SELECTED VS UNSELECTED PERFORMANCE
# =============================================================================

print("\nSTEP 5 — SELECTED VS UNSELECTED PERFORMANCE")

performance_rows = []

for category in list(CATEGORIES) + ["ALL"]:

    category_df = (
        test if category == "ALL"
        else test[test["category"] == category]
    )

    for cohort_name, subset in [
        ("Selected", category_df[category_df["selected"]]),
        ("Unselected", category_df[~category_df["selected"]]),
        ("Full_Test", category_df)
    ]:

        for name in FROZEN:

            performance_rows.append({
                "category": category,
                "cohort": cohort_name,
                "model": name,
                "n": len(subset),
                "correct": int(subset[f"{name}_correct"].sum()),
                "errors": int((~subset[f"{name}_correct"]).sum()),
                "accuracy": float(subset[f"{name}_correct"].mean())
            })

performance = pd.DataFrame(performance_rows)

performance.to_csv(
    TABLES / "Table_54D_Selected_Unselected_Performance.csv",
    index=False
)

print(
    performance[performance["category"] == "ALL"]
    .to_string(index=False)
)

# =============================================================================
# 6. EXACT RANDOM-SAMPLING PROBABILITY
# =============================================================================

print("\nSTEP 6 — RANDOM-SELECTION PLAUSIBILITY")

probability_rows = []

for name in FROZEN:

    category_probabilities = []

    for category in CATEGORIES:

        subset = test[test["category"] == category]

        N = len(subset)
        K = int(subset[f"{name}_correct"].sum())
        n = N_PER_CATEGORY

        # Probability of drawing n correct videos when sampling
        # uniformly without replacement from this category.
        p = float(hypergeom.pmf(n, N, K, n))

        category_probabilities.append(p)

        probability_rows.append({
            "model": name,
            "category": category,
            "population": N,
            "correct_population": K,
            "sample_size": n,
            "observed_correct": int(
                subset.loc[
                    subset["selected"], f"{name}_correct"
                ].sum()
            ),
            "all_correct_probability_under_SRS": p
        })

    probability_rows.append({
        "model": name,
        "category": "ALL_FOUR_CATEGORIES",
        "population": len(test),
        "correct_population": int(test[f"{name}_correct"].sum()),
        "sample_size": 48,
        "observed_correct": int(
            test.loc[test["selected"], f"{name}_correct"].sum()
        ),
        "all_correct_probability_under_SRS": float(
            np.prod(category_probabilities)
        )
    })

probabilities = pd.DataFrame(probability_rows)

probabilities.to_csv(
    TABLES / "Table_54E_Random_Sampling_Plausibility.csv",
    index=False
)

print(probabilities.to_string(index=False))

print(
    "\nIMPORTANT: These probabilities are descriptive under "
    "hypothetical uniform stratified sampling. They are not "
    "p-values proving or disproving selection bias, and the "
    "actual Cell 45 selection includes a recovered-file priority."
)

# =============================================================================
# 7. FINAL VERDICT
# =============================================================================

selected_df = test[test["selected"]]

selected_full_errors = int(
    (~selected_df["Full_SSL_correct"]).sum()
)

selected_nossl_errors = int(
    (~selected_df["NoSSL_correct"]).sum()
)

if selected_full_errors == 0 and selected_nossl_errors == 0:
    correctness_verdict = (
        "Both models classify all 48 selected originals correctly."
    )
else:
    correctness_verdict = (
        "At least one model has errors in the selected cohort."
    )

if selection_exact_match:
    selection_verdict = (
        "The saved cohort is reproducible from the verified Cell 45 "
        "selection procedure using the currently available recovered-file "
        "inventory. The verified code does not filter on correctness."
    )
else:
    selection_verdict = (
        "The saved cohort does not exactly reproduce from the current "
        "recovered-file inventory. Historical selection provenance "
        "cannot be fully reconstructed from the current files alone."
    )

report = {
    "experiment": "Cell 54 robustness selection-bias audit",
    "frozen_test_n": len(test),
    "selected_n": len(selected_df),
    "selected_category_counts": counts.to_dict(),
    "original_selection_seed": SEED,
    "original_selection_method": (
        "One already-recovered file prioritized per category when "
        "available, then random sampling without replacement."
    ),
    "verified_selection_code_filters_by_correctness": False,
    "exact_selection_reconstruction": selection_exact_match,
    "saved_only_count": len(only_actual),
    "reconstructed_only_count": len(only_reconstructed),
    "selected_full_ssl_errors": selected_full_errors,
    "selected_nossl_errors": selected_nossl_errors,
    "correctness_verdict": correctness_verdict,
    "selection_verdict": selection_verdict,
    "limitations": [
        "The recovered-file inventory may have changed since selection.",
        "A restored selection file may have been created by an earlier run.",
        "Code inspection cannot prove that no unrecorded manual selection occurred.",
        "The selected cohort is category-balanced, not population-representative.",
        "The full test contains strong codec-label confounding.",
        "Simple random sampling probabilities are hypothetical and do "
        "not model the recovered-file priority."
    ],
    "training": False,
    "inference": False,
    "downloads": False,
    "created_utc": datetime.now(timezone.utc).isoformat()
}

audit_path = LOGS / "Cell54_Final_Selection_Bias_Audit.json"

audit_path.write_text(
    json.dumps(report, indent=2, default=str)
)

summary_path = REPORTS / "Cell54_Selection_Audit_Summary.txt"

summary_path.write_text(
    "\n".join([
        "CELL 54 — SELECTION AUDIT",
        "",
        f"Selected cohort: {len(selected_df)} / {len(test)}",
        f"Exact selection reconstruction: {selection_exact_match}",
        f"Full SSL selected errors: {selected_full_errors}",
        f"NoSSL selected errors: {selected_nossl_errors}",
        "",
        correctness_verdict,
        selection_verdict,
        "",
        "No training, inference, or downloads performed."
    ])
)

print("\n" + "=" * 90)
print("CELL 54 — AUDIT COMPLETED")
print("=" * 90)

print("\nSELECTION RECONSTRUCTION")
print("Exact match:", selection_exact_match)
print("Saved-only:", len(only_actual))
print("Reconstructed-only:", len(only_reconstructed))

print("\nSELECTED COHORT ERRORS")
print("Full SSL:", selected_full_errors)
print("NoSSL:", selected_nossl_errors)

print("\nSELECTION VERDICT")
print(selection_verdict)

print("\nCORRECTNESS VERDICT")
print(correctness_verdict)

print("\nTABLES:", TABLES)
print("REPORT:", summary_path)
print("AUDIT:", audit_path)
print("=" * 90)