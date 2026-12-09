
# ============================================================
# R21D-FIX — FINAL DIAGNOSTIC EVIDENCE VERIFICATION
# Exact source filenames and confirmed prediction schemas
# CPU only | No training | No inference | No re-encoding
# ============================================================

from pathlib import Path
from scipy.stats import binomtest
from datetime import datetime
from google.colab import files
import pandas as pd
import numpy as np
import hashlib
import zipfile
import json
import re
import time
import shutil

START = time.time()

ROOT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

OUT = ROOT / "13_Major_Revision" / "R21D_Final_Verification"
OUT.mkdir(parents=True, exist_ok=True)

assert ROOT.exists(), "Project directory not found."

print("=" * 75)
print("R21D-FIX — FINAL DIAGNOSTIC EVIDENCE VERIFICATION")
print("=" * 75)

# ============================================================
# 1. EXACT SOURCE FILE DISCOVERY
# ============================================================

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

SOURCE_NAMES = [
    "Cell45_Frozen_Cohort_Selection.csv",
    "Cell45_Processing_Manifest.csv",
    "Cell46_Paired_Media_Verification.csv",
    "Cell49_Media_Manifest.csv",
    "Table_49A_Stream_Copy_Integrity.csv",
    "Cell50_Remux_Integrity_Manifest.csv",
    "Cell50_All_Five_Condition_Predictions.csv",
    "Cell53_AMP_Five_Condition_Video_Predictions.csv",
    "Cell53_Five_Condition_Media_Manifest.csv",
    "Table_54A_Selection_Reconstruction.csv",
    "Table_50A_Inference_Consistency.csv",
    "Table_52A_Three_Way_Probability_Comparison.csv",
    "Table_53C_Category_Specific_AMP_Performance.csv",
    "final_decision_threshold.json",
    "nossl_decision_threshold.json",
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
]

sources = {}
issues = []
inventory = []

print("\n[1] Locating exact evidence files")

for name in SOURCE_NAMES:

    matches = sorted(
        p for p in ROOT.rglob(name)
        if OUT not in p.parents
    )

    if not matches:
        print("MISSING:", name)
        issues.append(f"Missing source: {name}")
        continue

    hashes = {sha256(p) for p in matches}

    if len(hashes) != 1:
        print("CONFLICTING COPIES:", name)
        issues.append(f"Conflicting source copies: {name}")
        continue

    sources[name] = matches[0]

    inventory.append({
        "filename": name,
        "relative_path": str(
            matches[0].relative_to(ROOT)
        ),
        "bytes": matches[0].stat().st_size,
        "sha256": sha256(matches[0]),
        "identical_copies": len(matches)
    })

    print("FOUND:", name)

pd.DataFrame(inventory).to_csv(
    OUT / "R21D_Source_Inventory.csv",
    index=False
)

def read_csv(name):
    assert name in sources, f"Unavailable source: {name}"
    return pd.read_csv(sources[name])

# ============================================================
# 2. VERIFY ORIGINAL DIAGNOSTIC COHORT
# ============================================================

print("\n[2] Verifying original diagnostic cohort")

cohort = read_csv(
    "Cell45_Frozen_Cohort_Selection.csv"
)

assert len(cohort) == 48
assert cohort["relative_path"].nunique() == 48
assert cohort["split"].eq("test").all()
assert cohort["binary_label"].isin([0, 1]).all()

category_counts = cohort[
    "category_inventory"
].value_counts()

assert len(category_counts) == 4
assert category_counts.eq(12).all()

split = read_csv(
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

fields = [
    "relative_path",
    "binary_label",
    "category_inventory",
    "split",
    "sha256"
]

reference = split[fields].copy()

cohort_check = cohort[fields].merge(
    reference,
    on="relative_path",
    how="left",
    suffixes=("_cohort", "_split"),
    validate="one_to_one"
)

for col in fields[1:]:

    cohort_check[f"{col}_matches"] = (
        cohort_check[f"{col}_cohort"]
        == cohort_check[f"{col}_split"]
    )

    assert cohort_check[
        f"{col}_matches"
    ].all(), f"Cohort mismatch: {col}"

cohort_check.to_csv(
    OUT / "R21D_Diagnostic_Cohort_Verification.csv",
    index=False
)

COHORT_IDS = set(cohort["relative_path"])

LABELS = cohort.set_index(
    "relative_path"
)["binary_label"]

CATEGORIES = cohort.set_index(
    "relative_path"
)["category_inventory"]

print("Cohort verification: PASSED")
print(category_counts.to_string())
print("Authentic videos:", int((LABELS == 0).sum()))
print("Manipulated videos:", int((LABELS == 1).sum()))

# ============================================================
# 3. FROZEN THRESHOLD VERIFICATION
# ============================================================

print("\n[3] Verifying frozen thresholds")

# Exact historical thresholds established during R6.
EXPECTED_THRESHOLDS = {
    "Full_SSL": 0.75732421875,
    "NoSSL": 0.556396484375
}

THRESHOLD_FILES = {
    "Full_SSL": "final_decision_threshold.json",
    "NoSSL": "nossl_decision_threshold.json"
}

def numeric_fields(obj, prefix=""):

    result = []

    if isinstance(obj, dict):

        for k, v in obj.items():
            result.extend(
                numeric_fields(v, f"{prefix}/{k}")
            )

    elif isinstance(obj, list):

        for i, v in enumerate(obj):
            result.extend(
                numeric_fields(v, f"{prefix}/{i}")
            )

    elif isinstance(obj, (int, float)):

        if not isinstance(obj, bool):
            result.append((prefix, float(obj)))

    return result

thresholds = {}
threshold_audit = {}

for model, filename in THRESHOLD_FILES.items():

    expected = EXPECTED_THRESHOLDS[model]

    assert filename in sources

    obj = json.loads(
        sources[filename].read_text()
    )

    matches = [
        {"json_path": path, "value": value}
        for path, value in numeric_fields(obj)
        if "threshold" in path.lower()
        and abs(value - expected) <= 1e-12
    ]

    thresholds[model] = expected

    threshold_audit[model] = {
        "historical_threshold": expected,
        "matching_json_fields": matches,
        "threshold_value_found": bool(matches),
        "saved_decisions_checked_below": True
    }

    print(model, ":", expected)
    print("Matching threshold fields:", matches)

    if not matches:
        issues.append(
            f"{model}: historical threshold not found "
            "in a named threshold JSON field."
        )

# ============================================================
# 4. LOAD BOTH COMPLETE PREDICTION TABLES
# ============================================================

print("\n[4] Loading FP32 and AMP diagnostic predictions")

MODELS = ["Full_SSL", "NoSSL"]

CONDITIONS = [
    "original",
    "remux",
    "audio_only",
    "video_only",
    "both"
]

def canonical_condition(value):

    s = re.sub(
        r"[^a-z0-9]+", "_",
        str(value).lower()
    ).strip("_")

    if "remux" in s or "container_only" in s:
        return "remux"

    if "audio_only" in s or "audioonly" in s:
        return "audio_only"

    if "video_only" in s or "videoonly" in s:
        return "video_only"

    if (
        "normalized" in s
        or "normalised" in s
        or "both" in s
        or "combined" in s
        or "audio_video" in s
        or "reencoded" in s
        or "re_encoded" in s
    ):
        return "both"

    if "original" in s or s == "orig":
        return "original"

    raise ValueError(
        f"Unknown encoding condition: {value}"
    )

def load_predictions(
    filename,
    condition_column,
    decision_suffix,
    protocol
):

    df = read_csv(filename)

    assert len(df) == 240

    print(
        protocol, "raw conditions:",
        df[condition_column].unique().tolist()
    )

    df["condition_standard"] = df[
        condition_column
    ].map(canonical_condition)

    assert set(df["relative_path"]) == COHORT_IDS

    assert set(
        df["condition_standard"]
    ) == set(CONDITIONS)

    assert not df.duplicated(
        ["relative_path", "condition_standard"]
    ).any()

    assert df.groupby(
        "condition_standard"
    ).size().eq(48).all()

    assert df["binary_label"].eq(
        df["relative_path"].map(LABELS)
    ).all()

    records = []

    for model in MODELS:

        prob_col = f"{model}_probability"
        pred_col = f"{model}_{decision_suffix}"

        scores = pd.to_numeric(
            df[prob_col], errors="raise"
        )

        assert scores.notna().all()
        assert scores.between(0, 1).all()

        recomputed = (
            scores >= thresholds[model]
        ).astype(int)

        saved = pd.to_numeric(
            df[pred_col], errors="raise"
        )

        mismatch = int(
            recomputed.ne(saved).sum()
        )

        print(
            protocol, model,
            "frozen decision mismatches:", mismatch
        )

        assert mismatch == 0, (
            f"Saved threshold decisions differ: "
            f"{protocol}, {model}"
        )

        for i in df.index:

            records.append({
                "protocol": protocol,
                "relative_path": df.loc[
                    i, "relative_path"
                ],
                "category": CATEGORIES.loc[
                    df.loc[i, "relative_path"]
                ],
                "label": int(
                    df.loc[i, "binary_label"]
                ),
                "condition": df.loc[
                    i, "condition_standard"
                ],
                "model": model,
                "score": float(scores.loc[i]),
                "prediction": int(
                    recomputed.loc[i]
                ),
                "threshold": thresholds[model]
            })

    result = pd.DataFrame(records)

    assert len(result) == 480

    return result

fp32 = load_predictions(
    "Cell50_All_Five_Condition_Predictions.csv",
    "encoding",
    "prediction_frozen",
    "Cell50_FP32"
)

amp = load_predictions(
    "Cell53_AMP_Five_Condition_Video_Predictions.csv",
    "condition",
    "prediction",
    "Cell53_AMP"
)

all_predictions = pd.concat(
    [fp32, amp],
    ignore_index=True
)

all_predictions.to_csv(
    OUT / "R21D_All_Verified_Predictions.csv",
    index=False
)

print("Verified prediction records:", len(all_predictions))

# ============================================================
# 5. STREAM-COPY INTEGRITY VERIFICATION
# ============================================================

print("\n[5] Verifying stream-copy integrity evidence")

def as_boolean(series):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "1.0": True,
        "0.0": False
    }

    converted = series.astype(str).str.lower().map(
        mapping
    )

    assert converted.notna().all(), (
        "Unrecognized boolean evidence"
    )

    return converted.astype(bool)

def verify_ids(df):

    assert len(df) == 48
    assert df["relative_path"].nunique() == 48
    assert set(df["relative_path"]) == COHORT_IDS

stream = read_csv(
    "Table_49A_Stream_Copy_Integrity.csv"
)

remux = read_csv(
    "Cell50_Remux_Integrity_Manifest.csv"
)

verify_ids(stream)
verify_ids(remux)

integrity_checks = {
    "Video-only: audio packet payload preserved":
        as_boolean(stream[
            "audio_packet_payload_preserved_in_video_only"
        ]),

    "Audio-only: video packet payload preserved":
        as_boolean(stream[
            "video_packet_payload_preserved_in_audio_only"
        ]),

    "Video-only: audio packet count preserved":
        stream["original_audio_packets"].eq(
            stream["copied_audio_packets"]
        ),

    "Audio-only: video packet count preserved":
        stream["original_video_packets"].eq(
            stream["copied_video_packets"]
        ),

    "Remux: video packet payload preserved":
        as_boolean(remux[
            "video_packet_payloads_preserved"
        ]),

    "Remux: audio packet payload preserved":
        as_boolean(remux[
            "audio_packet_payloads_preserved"
        ]),

    "Remux: video codec preserved":
        remux["original_video_codec"].eq(
            remux["remux_video_codec"]
        ),

    "Remux: audio codec preserved":
        remux["original_audio_codec"].eq(
            remux["remux_audio_codec"]
        ),

    "Remux: historical integrity check":
        as_boolean(remux["passed"])
}

integrity = pd.DataFrame([
    {
        "verification": name,
        "n": len(values),
        "passed": int(values.sum()),
        "failed": int((~values).sum()),
        "all_passed": bool(values.all())
    }
    for name, values in integrity_checks.items()
])

integrity.to_csv(
    OUT / "R21D_Stream_Copy_Integrity_Verification.csv",
    index=False
)

print(integrity.to_string(index=False))

if not integrity["all_passed"].all():
    issues.append(
        "One or more historical stream-copy checks failed."
    )

# ============================================================
# 6. MEDIA MANIFEST AND COHORT RECONSTRUCTION
# ============================================================

print("\n[6] Media provenance and cohort reconstruction")

media = read_csv(
    "Cell53_Five_Condition_Media_Manifest.csv"
)

assert len(media) == 240

media["condition_standard"] = media[
    "condition"
].map(canonical_condition)

assert set(media["relative_path"]) == COHORT_IDS

assert not media.duplicated(
    ["relative_path", "condition_standard"]
).any()

assert media.groupby(
    "condition_standard"
).size().eq(48).all()

assert media["binary_label"].eq(
    media["relative_path"].map(LABELS)
).all()

valid_hashes = media["media_sha256"].astype(
    str
).str.fullmatch(r"[a-fA-F0-9]{64}")

assert valid_hashes.all()
assert (media["media_size_bytes"] > 0).all()

# Compare recorded original media hashes with frozen split.
original_media = media[
    media["condition_standard"].eq("original")
].copy()

expected_hashes = cohort.set_index(
    "relative_path"
)["sha256"]

assert original_media["media_sha256"].str.lower().eq(
    original_media["relative_path"].map(
        expected_hashes
    ).str.lower()
).all()

selection = read_csv(
    "Table_54A_Selection_Reconstruction.csv"
)

verify_ids(selection)

assert as_boolean(
    selection["in_saved_selection"]
).all()

assert as_boolean(
    selection["in_reconstructed_selection"]
).all()

# Check current media only where recorded paths still exist.
# Missing historical media are not treated as hash matches.

media_rows = []

for _, row in media.iterrows():

    p = Path(str(row["media_path"]))
    exists = p.is_file()

    actual_hash = sha256(p) if exists else None

    match = (
        actual_hash.lower()
        == str(row["media_sha256"]).lower()
        if exists else None
    )

    media_rows.append({
        "relative_path": row["relative_path"],
        "condition": row["condition_standard"],
        "recorded_sha256": row["media_sha256"],
        "current_file_available": exists,
        "current_sha256": actual_hash,
        "current_hash_matches": match
    })

media_check = pd.DataFrame(media_rows)

media_check.to_csv(
    OUT / "R21D_Media_Provenance_Verification.csv",
    index=False
)

available = int(
    media_check["current_file_available"].sum()
)

hash_mismatches = int(
    media_check["current_hash_matches"].eq(False).sum()
)

print("Recorded media manifest: 240/240")
print("Original recorded hashes: 48/48 match frozen split")
print("Reconstructed cohort: 48/48")
print("Current media files available:", available)
print("Current media hash mismatches:", hash_mismatches)

if hash_mismatches:
    issues.append(
        "Current media hash mismatch detected."
    )

# ============================================================
# 7. RECOMPUTE ALL PAIRED STATISTICAL TESTS
# ============================================================

print("\n[7] Recomputing paired statistical tests")

def holm(pvalues):

    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)

    adjusted = np.maximum.accumulate(
        (m - np.arange(m)) * p[order]
    )

    output = np.empty(m)
    output[order] = np.minimum(adjusted, 1)

    return output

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

stats_rows = []
paired_rows = []
category_rows = []

for protocol, protocol_df in all_predictions.groupby(
    "protocol"
):

    for model in MODELS:

        d = protocol_df[
            protocol_df["model"].eq(model)
        ]

        probs = d.pivot(
            index="relative_path",
            columns="condition",
            values="score"
        )

        pred = d.pivot(
            index="relative_path",
            columns="condition",
            values="prediction"
        )

        labels = LABELS.reindex(pred.index)

        original = pred["original"]
        correct_original = original.eq(labels)

        for condition in CONDITIONS:

            current = pred[condition]
            correct = current.eq(labels)

            for category in sorted(
                CATEGORIES.unique()
            ):

                mask = CATEGORIES.reindex(
                    pred.index
                ).eq(category)

                category_rows.append({
                    "protocol": protocol,
                    "model": model,
                    "condition": condition,
                    "category": category,
                    "n": int(mask.sum()),
                    "correct": int(
                        correct[mask].sum()
                    ),
                    "accuracy": float(
                        correct[mask].mean()
                    )
                })

            if condition == "original":
                continue

            flips = original.ne(current)

            b = int((
                correct_original & ~correct
            ).sum())

            c = int((
                ~correct_original & correct
            ).sum())

            assert b + c == int(flips.sum())

            raw_p = (
                binomtest(
                    b, b+c, 0.5,
                    alternative="two-sided"
                ).pvalue
                if b+c else 1.0
            )

            stats_rows.append({
                "protocol": protocol,
                "model": model,
                "condition": condition,
                "n": 48,
                "original_correct":
                    int(correct_original.sum()),
                "transformed_correct":
                    int(correct.sum()),
                "original_accuracy":
                    float(correct_original.mean()),
                "transformed_accuracy":
                    float(correct.mean()),
                "accuracy_change_pp":
                    float(100 * (
                        correct.mean()
                        - correct_original.mean()
                    )),
                "prediction_flips":
                    int(flips.sum()),
                "correct_to_incorrect": b,
                "incorrect_to_correct": c,
                "mcnemar_exact_p": raw_p,
                "historical_expected_flips":
                    EXPECTED_FLIPS[model][condition],
                "historical_flips_match":
                    int(flips.sum())
                    == EXPECTED_FLIPS[model][condition],
                "mean_signed_score_change":
                    float((
                        probs[condition]
                        - probs["original"]
                    ).mean()),
                "mean_absolute_score_change":
                    float((
                        probs[condition]
                        - probs["original"]
                    ).abs().mean())
            })

            for video_id in pred.index:

                paired_rows.append({
                    "protocol": protocol,
                    "model": model,
                    "relative_path": video_id,
                    "condition": condition,
                    "label": int(labels.loc[video_id]),
                    "original_score":
                        probs.loc[video_id, "original"],
                    "transformed_score":
                        probs.loc[video_id, condition],
                    "original_prediction":
                        original.loc[video_id],
                    "transformed_prediction":
                        current.loc[video_id],
                    "prediction_flip":
                        bool(flips.loc[video_id])
                })

stats = pd.DataFrame(stats_rows)

stats["holm_p_within_model"] = stats.groupby(
    ["protocol", "model"]
)["mcnemar_exact_p"].transform(holm)

stats["holm_p_all_eight"] = stats.groupby(
    "protocol"
)["mcnemar_exact_p"].transform(holm)

stats.to_csv(
    OUT / "R21D_Verified_Statistical_Tests.csv",
    index=False
)

pd.DataFrame(paired_rows).to_csv(
    OUT / "R21D_Verified_Prediction_Flips.csv",
    index=False
)

pd.DataFrame(category_rows).to_csv(
    OUT / "R21D_Category_Performance.csv",
    index=False
)

publication = stats[
    stats["protocol"].eq("Cell53_AMP")
].copy()

publication.to_csv(
    OUT / "R21D_Publication_Table.csv",
    index=False
)

print("\nFINAL AMP DIAGNOSTIC RESULTS")

print(
    publication[
        [
            "model",
            "condition",
            "prediction_flips",
            "accuracy_change_pp",
            "mcnemar_exact_p",
            "holm_p_within_model",
            "holm_p_all_eight",
            "historical_flips_match"
        ]
    ].round(6).to_string(index=False)
)

if not publication["historical_flips_match"].all():
    issues.append(
        "AMP results differ from historical flip counts."
    )

# ============================================================
# 8. FP32 VERSUS AMP CONSISTENCY
# ============================================================

print("\n[8] Comparing FP32 and AMP protocols")

comparison = fp32.merge(
    amp,
    on=["relative_path", "model", "condition"],
    suffixes=("_fp32", "_amp"),
    validate="one_to_one"
)

assert len(comparison) == 480

comparison["absolute_score_difference"] = (
    comparison["score_fp32"]
    - comparison["score_amp"]
).abs()

comparison["decision_changed"] = (
    comparison["prediction_fp32"]
    != comparison["prediction_amp"]
)

comparison.to_csv(
    OUT / "R21D_FP32_AMP_Paired_Comparison.csv",
    index=False
)

protocol_summary = comparison.groupby(
    ["model", "condition"]
).agg(
    n=("relative_path", "size"),
    mean_absolute_difference=(
        "absolute_score_difference", "mean"
    ),
    maximum_absolute_difference=(
        "absolute_score_difference", "max"
    ),
    changed_decisions=(
        "decision_changed", "sum"
    )
).reset_index()

protocol_summary.to_csv(
    OUT / "R21D_FP32_AMP_Consistency_Summary.csv",
    index=False
)

print(protocol_summary.to_string(index=False))

# ============================================================
# 9. VERIFY AMP CATEGORY RESULTS AGAINST SAVED TABLE
# ============================================================

print("\n[9] Comparing saved category-level results")

saved_category = read_csv(
    "Table_53C_Category_Specific_AMP_Performance.csv"
)

saved_category["condition"] = saved_category[
    "condition"
].map(canonical_condition)

calculated_category = pd.DataFrame(category_rows)

calculated_category = calculated_category[
    calculated_category["protocol"].eq("Cell53_AMP")
].copy()

category_check = calculated_category.merge(
    saved_category,
    on=["model", "condition", "category"],
    suffixes=("_calculated", "_saved"),
    how="outer",
    indicator=True,
    validate="one_to_one"
)

category_check["matches"] = (
    category_check["_merge"].eq("both")
    & category_check["n_calculated"].eq(
        category_check["n_saved"]
    )
    & category_check["correct_calculated"].eq(
        category_check["correct_saved"]
    )
    & np.isclose(
        category_check["accuracy"],
        category_check["category_accuracy"],
        atol=1e-6,
        rtol=0
    )
)

category_check.to_csv(
    OUT / "R21D_Saved_Category_Result_Verification.csv",
    index=False
)

category_pass = bool(
    len(category_check) == 40
    and category_check["matches"].all()
)

print(
    "Category results matched:",
    int(category_check["matches"].sum()),
    "/", len(category_check)
)

if not category_pass:
    issues.append(
        "Saved category-level results require reconciliation."
    )

# ============================================================
# 10. RECOVER HISTORICAL FFMPEG SOURCE
# ============================================================

print("\n[10] Searching historical encoding implementation")

# Search Drive notebooks and locally uploaded notebooks.
# Also inspect archived source code without extracting media.

source_blocks = []

def inspect_source(name, content):

    try:

        if name.lower().endswith(".ipynb"):

            obj = json.loads(content)

            blocks = [
                (i, "".join(c.get("source", [])))
                for i, c in enumerate(
                    obj.get("cells", [])
                )
                if c.get("cell_type") == "code"
            ]

        else:
            blocks = [(None, content)]

        for index, source in blocks:

            low = source.lower()

            if (
                "ffmpeg" in low
                and any(
                    term in low
                    for term in [
                        "remux",
                        "audio_only",
                        "video_only",
                        "audio-only",
                        "video-only",
                        "isolated"
                    ]
                )
            ):

                source_blocks.append({
                    "source_file": name,
                    "cell_index": index,
                    "source_sha256": hashlib.sha256(
                        source.encode()
                    ).hexdigest(),
                    "source": source
                })

    except Exception as e:
        print("Source inspection warning:", name, str(e))

code_paths = set(ROOT.rglob("*.ipynb"))
code_paths.update(ROOT.rglob("*.py"))
code_paths.update(Path("/content").glob("*.ipynb"))

for p in sorted(code_paths):

    if p.is_file() and p.stat().st_size <= 50 * 1024**2:

        inspect_source(
            str(p),
            p.read_text(errors="replace")
        )

# Inspect compact archived code and notebooks.
archive_paths = set(ROOT.rglob("*.zip"))

for p in sorted(archive_paths):

    if OUT in p.parents:
        continue

    try:

        with zipfile.ZipFile(p) as z:

            for info in z.infolist():

                if (
                    info.filename.lower().endswith(
                        (".py", ".ipynb")
                    )
                    and info.file_size <= 50 * 1024**2
                ):

                    inspect_source(
                        str(p) + "::" + info.filename,
                        z.read(info).decode(
                            "utf-8", errors="replace"
                        )
                    )

    except Exception as e:

        print("Archive inspection warning:", p.name, str(e))

# Deduplicate identical recovered code.
unique_blocks = {}

for block in source_blocks:

    unique_blocks.setdefault(
        block["source_sha256"],
        block
    )

source_blocks = list(unique_blocks.values())

(OUT / "R21D_Historical_Encoding_Source.json").write_text(
    json.dumps(source_blocks, indent=2)
)

print("Unique relevant source blocks:", len(source_blocks))

if not source_blocks:
    issues.append(
        "Original FFmpeg diagnostic implementation not recovered. "
        "Historical packet-integrity evidence is available, "
        "but exact encoding commands remain unverified."
    )

# ============================================================
# 11. PUBLICATION-READY SUMMARY AND VERIFICATION REPORT
# ============================================================

print("\n[11] Preparing final verification report")

(OUT / "R21D_Threshold_Verification.json").write_text(
    json.dumps(threshold_audit, indent=2)
)

threshold_source_pass = all(
    item["threshold_value_found"]
    for item in threshold_audit.values()
)

numerical_pass = bool(
    publication["historical_flips_match"].all()
    and category_pass
)

stream_pass = bool(
    integrity["all_passed"].all()
)

report = {
    "stage": "R21D-FIX",
    "numerical_verification":
        "PASSED" if numerical_pass else "REVIEW_REQUIRED",
    "cohort_verification": "PASSED",
    "cohort_size": 48,
    "categories": {
        str(k): int(v)
        for k, v in category_counts.items()
    },
    "fp32_prediction_records": len(fp32),
    "amp_prediction_records": len(amp),
    "saved_decision_mismatches": 0,
    "threshold_source_values_found":
        threshold_source_pass,
    "stream_copy_integrity":
        "PASSED" if stream_pass else "REVIEW_REQUIRED",
    "stream_integrity_checks": len(integrity),
    "category_results_match": category_pass,
    "historical_media_manifest_records": len(media),
    "current_media_available": available,
    "current_media_hash_mismatches": hash_mismatches,
    "historical_ffmpeg_source_blocks":
        len(source_blocks),
    "historical_commands_manually_verified": False,
    "fp32_amp_changed_decisions": int(
        comparison["decision_changed"].sum()
    ),
    "amp_statistical_comparisons": len(publication),
    "amp_significant_within_model_holm": int(
        (publication["holm_p_within_model"] < 0.05).sum()
    ),
    "amp_significant_all_eight_holm": int(
        (publication["holm_p_all_eight"] < 0.05).sum()
    ),
    "holm_correction_families": [
        "four comparisons per model",
        "all eight comparisons per protocol"
    ],
    "issues": issues,
    "training_performed": False,
    "inference_performed": False,
    "reencoding_performed": False,
    "original_results_modified": False,
    "runtime_seconds": time.time() - START
}

(OUT / "R21D_Final_Verification_Report.json").write_text(
    json.dumps(report, indent=2)
)

# ============================================================
# 12. PACKAGE AND VERIFY ALL EVIDENCE
# ============================================================

print("\n[12] Packaging verified evidence")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

ZIP_NAME = (
    f"SMDNet_V2_R21D_Final_Evidence_{timestamp}.zip"
)

LOCAL_ZIP = Path("/content") / ZIP_NAME

archive_files = {
    f"Verification/{p.name}": p
    for p in OUT.glob("R21D_*")
    if p.is_file()
    and p.suffix in {".csv", ".json"}
    and p.name != "R21D_Evidence_Manifest.csv"
}

for name, path in sources.items():

    archive_files[f"Original_Evidence/{name}"] = path

manifest = pd.DataFrame([
    {
        "archive_path": name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path)
    }
    for name, path in sorted(archive_files.items())
])

manifest_path = OUT / "R21D_Evidence_Manifest.csv"

manifest.to_csv(manifest_path, index=False)

archive_files[
    "R21D_Evidence_Manifest.csv"
] = manifest_path

with zipfile.ZipFile(
    LOCAL_ZIP,
    "w",
    zipfile.ZIP_DEFLATED,
    compresslevel=6
) as z:

    for name, path in archive_files.items():
        z.write(path, arcname=name)

with zipfile.ZipFile(LOCAL_ZIP) as z:

    assert z.testzip() is None

    for _, row in manifest.iterrows():

        data = z.read(row["archive_path"])

        assert len(data) == row["bytes"]

        assert hashlib.sha256(
            data
        ).hexdigest() == row["sha256"]

FINAL_ZIP = OUT / ZIP_NAME

shutil.copy2(LOCAL_ZIP, FINAL_ZIP)

assert sha256(LOCAL_ZIP) == sha256(FINAL_ZIP)

# ============================================================
# 13. FINAL CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("R21D-FIX — FINAL SUMMARY")
print("=" * 75)

print("Numerical verification:", report["numerical_verification"])
print("Cohort verification: PASSED")
print("Frozen prediction decision mismatches: 0")
print("Threshold source verification:", threshold_source_pass)
print("Stream-copy integrity:", report["stream_copy_integrity"])
print("Category-level verification:", category_pass)
print("Current media files available:", available)
print("Current media hash mismatches:", hash_mismatches)
print("Historical source blocks:", len(source_blocks))
print("Statistical comparisons:", len(publication))
print("FP32/AMP changed decisions:",
      report["fp32_amp_changed_decisions"])

print(
    "Significant tests after within-model Holm:",
    report["amp_significant_within_model_holm"]
)

print(
    "Significant tests after eight-test Holm:",
    report["amp_significant_all_eight_holm"]
)

print("\nOutstanding issues:")

if issues:
    for issue in issues:
        print("-", issue)
else:
    print("No additional numerical or integrity issues.")

print(
    "- Exact historical FFmpeg commands require "
    "inspection of recovered source blocks."
)

print("\nZIP integrity: PASSED")
print("Evidence hashes: VERIFIED")
print("Archived evidence files:", len(manifest))
print("ZIP SHA-256:", sha256(FINAL_ZIP))

print("\nFINAL ZIP:", FINAL_ZIP)

print(
    "\nRuntime:",
    round(time.time() - START, 2),
    "seconds"
)

print("\nTraining: NO")
print("Inference: NO")
print("Re-encoding: NO")
print("Original results modified: NO")

print("\nR21D-FIX COMPLETED")

files.download(str(LOCAL_ZIP))
