
# ============================================================
# R21D — ISOLATED AUDIO/VIDEO DIAGNOSTIC EVIDENCE
# Discovery, verification, statistical analysis and packaging
# CPU only — no training, inference or video re-encoding
# ============================================================

from google.colab import drive, files
from pathlib import Path
from scipy.stats import binomtest
from datetime import datetime
import pandas as pd
import numpy as np
import hashlib
import itertools
import zipfile
import json
import re
import time

START = time.time()

drive.mount("/content/drive")

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

OUT = PROJECT / "13_Major_Revision" / "R21D_Diagnostic_Verification"
OUT.mkdir(parents=True, exist_ok=True)

assert PROJECT.is_dir(), "Project directory not found."

print("=" * 70)
print("R21D — DIAGNOSTIC-CONTROL EVIDENCE VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. Discover original diagnostic evidence
# ------------------------------------------------------------

print("\n[1] Discovering original evidence")

SEARCH_TERMS = [
    "diagnostic",
    "isolated",
    "remux",
    "audio_only",
    "video_only",
    "cell53",
    "cell54",
    "cell55",
    "encoding_variant",
    "codec_normalization"
]

EXTENSIONS = {
    ".csv", ".json", ".py", ".txt", ".md", ".ipynb"
}

candidates = []

for p in PROJECT.rglob("*"):

    if not p.is_file():
        continue

    if OUT in p.parents:
        continue

    if p.suffix.lower() not in EXTENSIONS:
        continue

    if p.stat().st_size > 50 * 1024**2:
        continue

    relative = str(p.relative_to(PROJECT))

    if any(t in relative.lower() for t in SEARCH_TERMS):
        candidates.append(p)

# Include original notebooks for source-code inspection.
for p in PROJECT.rglob("*.ipynb"):
    if OUT not in p.parents:
        if p.stat().st_size <= 50 * 1024**2:
            candidates.append(p)

candidates = sorted(set(candidates))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

inventory = pd.DataFrame([
    {
        "relative_path": str(p.relative_to(PROJECT)),
        "size_bytes": p.stat().st_size,
        "sha256": sha256_file(p)
    }
    for p in candidates
])

inventory.to_csv(
    OUT / "R21D_Evidence_Inventory.csv",
    index=False
)

print("Candidate evidence files:", len(candidates))

# ------------------------------------------------------------
# 2. Inspect CSV schemas
# ------------------------------------------------------------

print("\n[2] Inspecting numerical evidence")

csv_files = {}
schema_rows = []
blockers = []

for p in candidates:

    if p.suffix.lower() != ".csv":
        continue

    try:
        df = pd.read_csv(p)
        csv_files[p] = df

        schema_rows.append({
            "file": str(p.relative_to(PROJECT)),
            "rows": len(df),
            "columns": json.dumps(list(df.columns))
        })

        if 40 <= len(df) <= 500:
            print("\nFILE:", p.name)
            print("Rows:", len(df))
            print("Columns:", list(df.columns))

    except Exception as e:
        print("READ ERROR:", p.name, str(e))

pd.DataFrame(schema_rows).to_csv(
    OUT / "R21D_CSV_Schema_Inventory.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Extract historical encoding commands
# ------------------------------------------------------------

print("\n[3] Inspecting historical encoding source")

source_records = []

for p in candidates:

    if p.suffix.lower() not in {
        ".py", ".ipynb", ".txt", ".md"
    }:
        continue

    try:

        if p.suffix.lower() == ".ipynb":

            notebook = json.loads(
                p.read_text(encoding="utf-8")
            )

            sources = [
                (i, "".join(cell.get("source", [])))
                for i, cell in enumerate(
                    notebook.get("cells", [])
                )
                if cell.get("cell_type") == "code"
            ]

        else:

            sources = [
                (None, p.read_text(
                    encoding="utf-8",
                    errors="replace"
                ))
            ]

        for cell_index, source in sources:

            low = source.lower()

            if (
                "ffmpeg" in low
                and any(
                    term in low
                    for term in [
                        "remux",
                        "audio_only",
                        "video_only",
                        "isolated"
                    ]
                )
            ):

                source_records.append({
                    "file": str(p.relative_to(PROJECT)),
                    "notebook_cell_index": cell_index,
                    "source_sha256": hashlib.sha256(
                        source.encode("utf-8")
                    ).hexdigest(),
                    "source": source
                })

    except Exception as e:
        print("SOURCE ERROR:", p.name, str(e))

source_file = OUT / "R21D_Historical_Encoding_Source.json"

source_file.write_text(
    json.dumps(source_records, indent=2),
    encoding="utf-8"
)

print("Relevant source blocks:", len(source_records))

if not source_records:
    blockers.append(
        "Historical diagnostic encoding source not located."
    )

# ------------------------------------------------------------
# 4. Locate frozen model thresholds
# ------------------------------------------------------------

print("\n[4] Frozen decision thresholds")

THRESHOLD_FILES = {
    "Full_SSL": (
        PROJECT / "07_Logs" /
        "final_decision_threshold.json"
    ),
    "NoSSL": (
        PROJECT / "07_Logs" /
        "nossl_decision_threshold.json"
    )
}

threshold_records = {}
thresholds = {}

def extract_threshold(obj):

    preferred = {
        "threshold",
        "best_threshold",
        "selected_threshold",
        "decision_threshold",
        "optimal_threshold"
    }

    found = []

    def walk(x):

        if isinstance(x, dict):

            for key, value in x.items():

                if (
                    key.lower() in preferred
                    and isinstance(value, (float, int))
                    and not isinstance(value, bool)
                    and 0 <= value <= 1
                ):
                    found.append(float(value))

                elif isinstance(value, dict):
                    walk(value)

    walk(obj)

    unique = sorted(set(found))

    return unique[0] if len(unique) == 1 else None

for model, path in THRESHOLD_FILES.items():

    if not path.exists():
        blockers.append(
            f"Frozen threshold file missing: {model}"
        )
        continue

    obj = json.loads(path.read_text())
    threshold_records[model] = obj

    value = extract_threshold(obj)

    if value is None:

        blockers.append(
            f"Threshold field ambiguous: {model}"
        )

    else:

        thresholds[model] = value

        print(model, ":", value)

(OUT / "R21D_Threshold_Source.json").write_text(
    json.dumps(threshold_records, indent=2)
)

# Historical values are comparison targets only.
EXPECTED_THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

for model, value in thresholds.items():

    if abs(value - EXPECTED_THRESHOLDS[model]) > 1e-9:

        blockers.append(
            f"Threshold differs from historical value: {model}"
        )

# ------------------------------------------------------------
# 5. Identify per-video diagnostic predictions
# ------------------------------------------------------------

print("\n[5] Identifying paired prediction evidence")

CONDITIONS = [
    "original",
    "remux",
    "audio_only",
    "video_only",
    "both"
]

MODELS = ["Full_SSL", "NoSSL"]

def normalize_name(value):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).lower()
    ).strip("_")

def model_name(value):

    s = normalize_name(value)

    if (
        "nossl" in s
        or "no_ssl" in s
        or "without_ssl" in s
    ):
        return "NoSSL"

    if (
        "full_ssl" in s
        or s in {"full", "ssl", "smdnet_v2"}
    ):
        return "Full_SSL"

    return None

def condition_name(value):

    s = normalize_name(value)

    if "remux" in s or "container_only" in s:
        return "remux"

    if "audio_only" in s or "audioonly" in s:
        return "audio_only"

    if "video_only" in s or "videoonly" in s:
        return "video_only"

    if (
        "both" in s
        or "combined" in s
        or "audio_video" in s
        or "normalized" in s
        or "normalised" in s
        or "reencoded" in s
        or "re_encoded" in s
    ):
        return "both"

    if "original" in s or s == "orig":
        return "original"

    return None

def find_column(df, aliases):

    matches = [
        c for c in df.columns
        if normalize_name(c) in aliases
    ]

    return matches[0] if len(matches) == 1 else None

prediction_candidates = []

for path, df in csv_files.items():

    id_col = find_column(
        df,
        {
            "relative_path", "video_id",
            "video_path", "path", "rel_path",
            "rel", "filename"
        }
    )

    label_col = find_column(
        df,
        {
            "binary_label", "label",
            "y_true", "ground_truth", "target"
        }
    )

    if id_col is None or label_col is None:
        continue

    # --------------------------------------------------------
    # A. Wide-format paired probabilities
    # --------------------------------------------------------

    if len(df) == 48:

        mapping = {}

        for col in df.columns:

            name = normalize_name(col)

            # Avoid treating decision labels or correctness
            # indicators as continuous model probabilities.
            if any(
                t in name
                for t in [
                    "correct", "decision", "flip",
                    "pred_label", "threshold", "logit"
                ]
            ):
                continue

            model = model_name(col)
            condition = condition_name(col)

            if model and condition:

                mapping.setdefault(
                    (model, condition), []
                ).append(col)

        required = set(itertools.product(
            MODELS, CONDITIONS
        ))

        if (
            set(mapping) == required
            and all(len(v) == 1 for v in mapping.values())
        ):

            rows = []

            for (model, condition), columns in mapping.items():

                for _, row in df.iterrows():

                    rows.append({
                        "video_id": str(row[id_col]),
                        "label": row[label_col],
                        "model": model,
                        "condition": condition,
                        "score": row[columns[0]]
                    })

            prediction_candidates.append(
                (path, pd.DataFrame(rows))
            )

    # --------------------------------------------------------
    # B. Long-format paired probabilities
    # --------------------------------------------------------

    model_col = find_column(
        df, {"model", "model_name"}
    )

    condition_col = find_column(
        df,
        {
            "condition", "variant",
            "encoding_condition", "encoding_variant"
        }
    )

    score_col = find_column(
        df,
        {
            "score", "probability", "prob",
            "fake_probability", "fake_score",
            "y_prob", "pred_prob", "p_fake"
        }
    )

    if all(
        x is not None
        for x in [
            model_col, condition_col, score_col
        ]
    ):

        long_df = pd.DataFrame({
            "video_id": df[id_col].astype(str),
            "label": df[label_col],
            "model": df[model_col].map(model_name),
            "condition": df[condition_col].map(
                condition_name
            ),
            "score": df[score_col]
        })

        long_df = long_df.dropna(
            subset=["model", "condition"]
        )

        if len(long_df) == 480:

            prediction_candidates.append(
                (path, long_df)
            )

print(
    "Compatible prediction tables:",
    len(prediction_candidates)
)

for p, df in prediction_candidates:
    print(p.name, ":", len(df), "records")

# ------------------------------------------------------------
# 6. Validate candidate prediction tables
# ------------------------------------------------------------

valid_candidates = []

for path, df in prediction_candidates:

    df = df.copy()

    df["score"] = pd.to_numeric(
        df["score"], errors="coerce"
    )

    df["label"] = pd.to_numeric(
        df["label"], errors="coerce"
    )

    valid = (
        len(df) == 480
        and df["video_id"].nunique() == 48
        and df["score"].notna().all()
        and df["score"].between(0, 1).all()
        and df["label"].isin([0, 1]).all()
        and not df.duplicated(
            ["video_id", "model", "condition"]
        ).any()
        and df.groupby("video_id")[
            "label"
        ].nunique().eq(1).all()
        and df.groupby("video_id").size().eq(10).all()
        and df.groupby(
            ["model", "condition"]
        ).size().eq(48).all()
    )

    if valid:

        df = df.sort_values(
            ["video_id", "model", "condition"]
        ).reset_index(drop=True)

        valid_candidates.append((path, df))

predictions = None
prediction_source = None

if valid_candidates:

    first_path, first_df = valid_candidates[0]

    consistent = all(
        first_df.drop(columns="score").equals(
            df.drop(columns="score")
        )
        and np.allclose(
            first_df["score"],
            df["score"],
            rtol=0,
            atol=1e-9
        )
        for _, df in valid_candidates
    )

    if consistent:

        prediction_source = first_path
        predictions = first_df

        print(
            "Prediction source:",
            prediction_source
        )

    else:

        blockers.append(
            "Multiple conflicting prediction tables found."
        )

else:

    blockers.append(
        "No unambiguous complete 48-video prediction "
        "table identified. Inspect the schema inventory."
    )

# ------------------------------------------------------------
# 7. Verify diagnostic cohort against frozen split
# ------------------------------------------------------------

print("\n[6] Cohort verification")

SPLIT_FILE = (
    PROJECT / "02_Splits" /
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

cohort_verified = False

if predictions is not None and SPLIT_FILE.exists():

    split_df = pd.read_csv(SPLIT_FILE)

    cohort = predictions[
        ["video_id", "label"]
    ].drop_duplicates()

    category_col = find_column(
        split_df,
        {
            "category", "category_inventory",
            "manipulation_category", "video_category"
        }
    )

    if (
        "relative_path" in split_df.columns
        and "binary_label" in split_df.columns
        and category_col is not None
    ):

        reference = split_df[
            [
                "relative_path",
                "binary_label",
                "split",
                category_col
            ]
        ].copy()

        reference = reference.rename(
            columns={
                "relative_path": "video_id",
                category_col: "category"
            }
        )

        merged = cohort.merge(
            reference,
            on="video_id",
            how="left",
            validate="one_to_one"
        )

        merged.to_csv(
            OUT / "R21D_Diagnostic_Cohort_Verification.csv",
            index=False
        )

        counts = merged["category"].value_counts()

        cohort_verified = bool(
            len(merged) == 48
            and merged["split"].eq("test").all()
            and merged["label"].eq(
                merged["binary_label"]
            ).all()
            and len(counts) == 4
            and counts.eq(12).all()
        )

        print("Category distribution:")
        print(counts)

        print("Cohort verified:", cohort_verified)

if not cohort_verified:

    blockers.append(
        "Exact cohort identity/category verification "
        "not established."
    )

# ------------------------------------------------------------
# 8. Recompute paired statistics
# ------------------------------------------------------------

print("\n[7] Recomputing prediction flips and statistics")

EXPECTED_FLIPS = {
    "Full_SSL": {
        "remux": 0,
        "audio_only": 1,
        "video_only": 5,
        "both": 7
    },
    "NoSSL": {
        "remux": 0,
        "audio_only": 0,
        "video_only": 7,
        "both": 8
    }
}

def holm_adjust(pvalues):

    pvalues = np.asarray(pvalues, dtype=float)

    order = np.argsort(pvalues)
    m = len(pvalues)

    adjusted_sorted = np.maximum.accumulate(
        (m - np.arange(m)) * pvalues[order]
    )

    adjusted = np.empty(m)

    adjusted[order] = np.minimum(
        adjusted_sorted, 1.0
    )

    return adjusted

statistics = []
paired_rows = []

if (
    predictions is not None
    and set(thresholds) == set(MODELS)
):

    for model in MODELS:

        subset = predictions.loc[
            predictions["model"].eq(model)
        ].copy()

        wide = subset.pivot(
            index="video_id",
            columns="condition",
            values="score"
        )

        labels = subset.groupby(
            "video_id"
        )["label"].first().reindex(wide.index)

        threshold = thresholds[model]

        original_pred = (
            wide["original"] >= threshold
        ).astype(int)

        original_correct = original_pred.eq(labels)

        for condition in CONDITIONS[1:]:

            transformed_pred = (
                wide[condition] >= threshold
            ).astype(int)

            transformed_correct = (
                transformed_pred.eq(labels)
            )

            flips = original_pred.ne(
                transformed_pred
            )

            # Correct -> incorrect
            b = int((
                original_correct
                & ~transformed_correct
            ).sum())

            # Incorrect -> correct
            c = int((
                ~original_correct
                & transformed_correct
            ).sum())

            p_raw = (
                binomtest(
                    b, b + c, p=0.5,
                    alternative="two-sided"
                ).pvalue
                if b + c > 0
                else 1.0
            )

            assert int(flips.sum()) == b + c

            statistics.append({
                "model": model,
                "condition": condition,
                "n": len(wide),
                "threshold": threshold,
                "original_accuracy":
                    original_correct.mean(),
                "transformed_accuracy":
                    transformed_correct.mean(),
                "accuracy_change_pp":
                    100 * (
                        transformed_correct.mean()
                        - original_correct.mean()
                    ),
                "prediction_flips":
                    int(flips.sum()),
                "expected_historical_flips":
                    EXPECTED_FLIPS[model][condition],
                "flip_count_matches":
                    int(flips.sum())
                    == EXPECTED_FLIPS[model][condition],
                "correct_to_incorrect": b,
                "incorrect_to_correct": c,
                "mcnemar_exact_p": p_raw,
                "mean_signed_score_change":
                    (
                        wide[condition]
                        - wide["original"]
                    ).mean(),
                "mean_absolute_score_change":
                    (
                        wide[condition]
                        - wide["original"]
                    ).abs().mean()
            })

            for video_id in wide.index:

                paired_rows.append({
                    "video_id": video_id,
                    "label": int(labels.loc[video_id]),
                    "model": model,
                    "condition": condition,
                    "threshold": threshold,
                    "original_score":
                        wide.loc[video_id, "original"],
                    "transformed_score":
                        wide.loc[video_id, condition],
                    "original_prediction":
                        int(original_pred.loc[video_id]),
                    "transformed_prediction":
                        int(transformed_pred.loc[video_id]),
                    "prediction_flip":
                        bool(flips.loc[video_id])
                })

    stats = pd.DataFrame(statistics)

    # Four comparisons per model.
    stats["holm_p_within_model"] = (
        stats.groupby("model")[
            "mcnemar_exact_p"
        ].transform(holm_adjust)
    )

    # Also provide a conservative eight-test family.
    stats["holm_p_all_eight"] = holm_adjust(
        stats["mcnemar_exact_p"]
    )

    stats.to_csv(
        OUT / "R21D_Verified_Statistical_Tests.csv",
        index=False
    )

    pd.DataFrame(paired_rows).to_csv(
        OUT / "R21D_Verified_Prediction_Flips.csv",
        index=False
    )

    predictions.to_csv(
        OUT / "R21D_Standardized_Predictions.csv",
        index=False
    )

    publication = stats[
        [
            "model",
            "condition",
            "n",
            "prediction_flips",
            "correct_to_incorrect",
            "incorrect_to_correct",
            "original_accuracy",
            "transformed_accuracy",
            "accuracy_change_pp",
            "mcnemar_exact_p",
            "holm_p_within_model",
            "holm_p_all_eight"
        ]
    ].copy()

    publication.to_csv(
        OUT / "R21D_Publication_Table.csv",
        index=False
    )

    print(publication.round(6).to_string(index=False))

    if not stats["flip_count_matches"].all():

        blockers.append(
            "Recomputed prediction flips differ "
            "from historical manuscript values."
        )

else:

    stats = pd.DataFrame()

    blockers.append(
        "Paired statistics could not be recomputed "
        "from unambiguous source evidence."
    )

# ------------------------------------------------------------
# 9. Encoding configuration evidence report
# ------------------------------------------------------------

print("\n[8] Encoding configuration evidence")

configuration = {
    "source_blocks_recovered": len(source_records),
    "expected_conditions": {
        "remux": {
            "video": "copy",
            "audio": "copy"
        },
        "audio_only": {
            "video": "copy",
            "audio": "reencode"
        },
        "video_only": {
            "video": "reencode",
            "audio": "copy"
        },
        "both": {
            "video": "reencode",
            "audio": "reencode"
        }
    },
    "historical_commands_manually_verified": False,
    "historical_output_streams_directly_verified": False,
    "source_review_required": True
}

(OUT / "R21D_Encoding_Configuration_Verification.json").write_text(
    json.dumps(configuration, indent=2)
)

# Source recovery is not the same as command verification.
# The extracted code must be inspected before claiming that
# every historical transformation has been verified.

# ------------------------------------------------------------
# 10. Generate final verification report
# ------------------------------------------------------------

print("\n[9] Final verification report")

numerical_pass = bool(
    not stats.empty
    and stats["flip_count_matches"].all()
    and cohort_verified
    and set(thresholds) == set(MODELS)
    and all(
        abs(
            thresholds[m] - EXPECTED_THRESHOLDS[m]
        ) <= 1e-9
        for m in MODELS
    )
)

report = {
    "stage": "R21D",
    "numerical_verification_status":
        "PASSED" if numerical_pass else "REVIEW_REQUIRED",
    "overall_status": "SOURCE_REVIEW_REQUIRED",
    "candidate_evidence_files": len(candidates),
    "compatible_prediction_tables":
        len(prediction_candidates),
    "valid_prediction_tables":
        len(valid_candidates),
    "prediction_source":
        str(prediction_source.relative_to(PROJECT))
        if prediction_source else None,
    "cohort_verified": cohort_verified,
    "thresholds": thresholds,
    "statistical_comparisons_recomputed": len(stats),
    "historical_source_blocks_recovered":
        len(source_records),
    "historical_commands_manually_verified": False,
    "holm_families": [
        "four comparisons per model",
        "all eight comparisons"
    ],
    "blockers": blockers,
    "model_training_performed": False,
    "model_inference_performed": False,
    "video_reencoding_performed": False,
    "existing_results_modified": False,
    "runtime_seconds": time.time() - START
}

REPORT_FILE = OUT / "R21D_Final_Verification_Report.json"

REPORT_FILE.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

# ------------------------------------------------------------
# 11. Create compact evidence package
# ------------------------------------------------------------

print("\n[10] Evidence packaging")

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

ZIP_NAME = (
    f"SMDNet_V2_R21D_Diagnostic_Evidence_{timestamp}.zip"
)

LOCAL_ZIP = Path("/content") / ZIP_NAME

archive_files = {
    f"Verification/{p.name}": p
    for p in OUT.glob("R21D_*")
    if p.is_file()
    and p.suffix in {".csv", ".json"}
}

if prediction_source:

    archive_files[
        "Original_Evidence/" +
        str(prediction_source.relative_to(PROJECT))
    ] = prediction_source

for model, path in THRESHOLD_FILES.items():

    if path.exists():

        archive_files[
            f"Original_Evidence/{path.name}"
        ] = path

# Include a manifest of all archived evidence.
manifest = pd.DataFrame([
    {
        "archive_path": name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path)
    }
    for name, path in sorted(
        archive_files.items()
    )
])

MANIFEST_FILE = OUT / "R21D_Evidence_Manifest.csv"

manifest.to_csv(MANIFEST_FILE, index=False)

archive_files[
    "R21D_Evidence_Manifest.csv"
] = MANIFEST_FILE

with zipfile.ZipFile(
    LOCAL_ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=9
) as archive:

    for name, path in archive_files.items():
        archive.write(path, arcname=name)

with zipfile.ZipFile(LOCAL_ZIP, "r") as archive:

    assert archive.testzip() is None

    for _, row in manifest.iterrows():

        content = archive.read(
            row["archive_path"]
        )

        assert len(content) == row["size_bytes"]

        assert hashlib.sha256(
            content
        ).hexdigest() == row["sha256"]

import shutil

FINAL_ZIP = OUT / ZIP_NAME

shutil.copy2(LOCAL_ZIP, FINAL_ZIP)

assert sha256_file(LOCAL_ZIP) == sha256_file(FINAL_ZIP)

print("\nZIP integrity: PASSED")
print("Archived evidence hashes: VERIFIED")
print("ZIP SHA-256:", sha256_file(FINAL_ZIP))

# ------------------------------------------------------------
# 12. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R21D FINAL SUMMARY")
print("=" * 70)

print(
    "Numerical verification:",
    report["numerical_verification_status"]
)

print("Cohort verified:", cohort_verified)
print("Statistical comparisons:", len(stats))
print("Historical source blocks:", len(source_records))

print("\nOutstanding issues:")

if blockers:

    for issue in blockers:
        print("-", issue)

else:

    print("No additional numerical blockers detected.")

print(
    "- Historical FFmpeg source requires "
    "final command-level inspection."
)

print("\nModel training: NO")
print("Model inference: NO")
print("Video re-encoding: NO")
print("Original results modified: NO")

print("\nFINAL EVIDENCE ZIP:")
print(FINAL_ZIP)

print(
    "\nRuntime:",
    round(time.time() - START, 2),
    "seconds"
)

print("\nR21D EVIDENCE COLLECTION COMPLETED")

if numerical_pass:

    print("R21D NUMERICAL VERIFICATION PASSED")

else:

    print("R21D NUMERICAL REVIEW REQUIRED")

files.download(str(LOCAL_ZIP))
