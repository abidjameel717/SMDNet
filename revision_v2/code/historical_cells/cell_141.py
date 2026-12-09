
# ============================================================
# R16A-4 & R16A-5
# Final Evidence Verification and Evidence Packaging
# ============================================================

from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import hashlib
import zipfile
import tempfile
import shutil
import json
import time
import os

START = time.time()

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
AUDIT_DIR = REVISION / "R16A_FFprobe_Audit"

OUTPUT_DIR = AUDIT_DIR / "Final_Evidence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_EXPECTED = 6411

print("=" * 70)
print("R16A-4 — FINAL EVIDENCE VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. Required evidence files
# ------------------------------------------------------------

REQUIRED = [
    "R16A_Existing_Media_Inventory.csv",
    "R16A2_Configuration_Report.json",
    "R16A3A_Original_Media_Hash_Verification.csv",
    "R16A3A_Dataset_Recovery_Report.json",
    "R16A3B_Pilot_FFprobe_Results.csv",
    "R16A3B_Pilot_Property_Summary.csv",
    "R16A3B_Pilot_Difference_Summary.csv",
    "R16A3B_Pilot_Audit_Report.json",
    "R16A3C_Full_FFprobe_Results.csv",
    "R16A3C_Property_Summary.csv",
    "R16A3C_Difference_Summary.csv",
    "R16A3C_Changed_Video_Properties.csv",
    "R16A3C_Run_Signature.json",
    "R16A3C_Full_Audit_Report.json"
]

print("\n[1] Required evidence verification")

for filename in REQUIRED:

    path = AUDIT_DIR / filename

    assert path.is_file(), f"Missing: {filename}"
    assert path.stat().st_size > 0, f"Empty: {filename}"

    print("VERIFIED:", filename)

print(f"\nRequired evidence: {len(REQUIRED)}/{len(REQUIRED)}")

# ------------------------------------------------------------
# 2. Utility functions
# ------------------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def true_mask(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )


def read_json(filename):

    return json.loads(
        (AUDIT_DIR / filename).read_text(
            encoding="utf-8"
        )
    )


def numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def assert_numeric_equal(a, b, name):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    assert np.isfinite(a).all(), (
        f"Non-finite values: {name}"
    )

    assert np.isfinite(b).all(), (
        f"Non-finite reference values: {name}"
    )

    assert np.allclose(
        a, b,
        rtol=0,
        atol=1e-9
    ), f"Mismatch: {name}"


# ------------------------------------------------------------
# 3. Load frozen original split and audit results
# ------------------------------------------------------------

print("\n[2] Cohort completeness verification")

SPLIT_FILE = (
    PROJECT / "02_Splits" /
    "fakeavceleb_source_disjoint_split_seed42_media_audited.csv"
)

assert SPLIT_FILE.is_file()

split_df = pd.read_csv(SPLIT_FILE)

expected = split_df.loc[
    split_df["split"].isin(
        ["validation", "test"]
    )
].copy()

results = pd.read_csv(
    AUDIT_DIR /
    "R16A3C_Full_FFprobe_Results.csv"
)

assert len(split_df) == 21476
assert len(expected) == TOTAL_EXPECTED
assert len(results) == TOTAL_EXPECTED

assert expected["relative_path"].is_unique
assert results["relative_path"].is_unique

assert set(results["relative_path"]) == set(
    expected["relative_path"]
)

assert true_mask(results["audit_success"]).all()

cohort = results[
    ["relative_path", "split", "binary_label"]
].merge(
    expected[
        ["relative_path", "split", "binary_label"]
    ],
    on="relative_path",
    suffixes=("_audit", "_frozen"),
    validate="one_to_one"
)

assert (
    cohort["split_audit"]
    == cohort["split_frozen"]
).all()

assert (
    cohort["binary_label_audit"]
    == cohort["binary_label_frozen"]
).all()

assert (results["split"] == "validation").sum() == 3237
assert (results["split"] == "test").sum() == 3174

assert (results["binary_label"] == 0).sum() == 144
assert (results["binary_label"] == 1).sum() == 6267

print(pd.crosstab(
    results["split"],
    results["binary_label"],
    margins=True
))

print("Missing records: 0")
print("Duplicate records: 0")
print("Partition mismatches: 0")
print("Label mismatches: 0")

# ------------------------------------------------------------
# 4. Verify original media hash evidence
# ------------------------------------------------------------

print("\n[3] Original media hash evidence")

hashes = pd.read_csv(
    AUDIT_DIR /
    "R16A3A_Original_Media_Hash_Verification.csv"
)

assert len(hashes) == TOTAL_EXPECTED
assert hashes["relative_path"].is_unique

assert set(hashes["relative_path"]) == set(
    expected["relative_path"]
)

assert true_mask(hashes["hash_match"]).all()

hash_check = hashes.merge(
    expected[["relative_path", "sha256"]],
    on="relative_path",
    validate="one_to_one"
)

for col in [
    "expected_sha256",
    "actual_sha256",
    "sha256"
]:

    hash_check[col] = (
        hash_check[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    assert hash_check[col].str.fullmatch(
        r"[0-9a-f]{64}"
    ).all()

assert (
    hash_check["expected_sha256"]
    == hash_check["actual_sha256"]
).all()

assert (
    hash_check["actual_sha256"]
    == hash_check["sha256"]
).all()

recovery = read_json(
    "R16A3A_Dataset_Recovery_Report.json"
)

assert recovery["verified_sha256"] == TOTAL_EXPECTED
assert recovery["failed_sha256"] == 0

assert recovery["split_file_sha256"] == sha256_file(
    SPLIT_FILE
)

print("Recorded original SHA-256 matches: 6411/6411")
print("Recorded hash mismatches: 0")
print("Frozen split hash: VERIFIED")

# ------------------------------------------------------------
# 5. Verify historical encoding configuration
# ------------------------------------------------------------

print("\n[4] Historical encoding configuration")

signature = read_json(
    "R16A3C_Run_Signature.json"
)

report = read_json(
    "R16A3C_Full_Audit_Report.json"
)

pilot_report = read_json(
    "R16A3B_Pilot_Audit_Report.json"
)

ORIGINAL_CODE = (
    REVISION / "Code" / "Original_Cell56.py"
)

assert ORIGINAL_CODE.is_file()

code_hash = sha256_file(ORIGINAL_CODE)

assert code_hash == (
    "3a0c4dc14a3c91d41b0cbc716b005db192047c6f71db6f3517665715a92fdcbe"
)

assert signature["historical_code_sha256"] == code_hash

EXPECTED_ARGS = [
    "-map", "0:v:0",
    "-map", "0:a:0",
    "-c:v", "libx264",
    "-preset", "medium",
    "-crf", "18",
    "-pix_fmt", "yuv420p",
    "-c:a", "aac",
    "-b:a", "192k",
    "-ar", "16000",
    "-ac", "1",
    "-movflags", "+faststart",
    "-threads", "1"
]

assert signature["encoding_arguments"] == EXPECTED_ARGS
assert pilot_report["encoding_arguments"] == EXPECTED_ARGS

assert "6.1.1-3ubuntu5" in signature["ffmpeg_version"]

assert (
    signature["ffmpeg_version"]
    == pilot_report["ffmpeg_version"]
)

assert (
    signature["ffprobe_version"]
    == pilot_report["ffprobe_version"]
)

assert signature["fps_tolerance"] == 0.001

assert (
    signature["frame_count_method"]
    == "ffprobe_count_frames"
)

for key, value in signature.items():

    assert report[key] == value, (
        f"Run signature mismatch: {key}"
    )

cohort_signature = hashlib.sha256(
    hashes[
        ["relative_path", "actual_sha256", "split"]
    ]
    .sort_values("relative_path")
    .to_csv(index=False)
    .encode("utf-8")
).hexdigest()

assert (
    cohort_signature
    == signature["cohort_signature"]
)

assert report["complete"] is True
assert report["successful_audits"] == TOTAL_EXPECTED
assert report["remaining_audits"] == 0
assert report["failures_this_session"] == 0

assert report["validation_completed"] == 3237
assert report["test_completed"] == 3174

assert report["historical_output_files_directly_verified"] is False

for field in [
    "model_training_performed",
    "model_inference_performed",
    "existing_results_modified"
]:

    assert report[field] is False

print("Historical source code: VERIFIED")
print("Encoding arguments: VERIFIED")
print("Cohort signature: VERIFIED")
print("Run signature: VERIFIED")
print("FFmpeg:", signature["ffmpeg_version"])
print("FFprobe:", signature["ffprobe_version"])

# ------------------------------------------------------------
# 6. Verify pilot reuse
# ------------------------------------------------------------

print("\n[5] Pilot evidence consistency")

pilot = pd.read_csv(
    AUDIT_DIR /
    "R16A3B_Pilot_FFprobe_Results.csv"
)

assert len(pilot) == 51
assert pilot["relative_path"].is_unique

assert true_mask(pilot["audit_success"]).all()

assert report["pilot_records_reused"] == len(pilot)

pilot_comparison = pilot.merge(
    results,
    on="relative_path",
    suffixes=("_pilot", "_full"),
    validate="one_to_one"
)

assert len(pilot_comparison) == 51

for col in pilot.columns:

    if col == "relative_path":
        continue

    a = pilot_comparison[f"{col}_pilot"]
    b = pilot_comparison[f"{col}_full"]

    if pd.api.types.is_numeric_dtype(a):

        assert np.allclose(
            a.astype(float),
            b.astype(float),
            rtol=0,
            atol=1e-9,
            equal_nan=True
        ), f"Pilot mismatch: {col}"

    else:

        assert (
            a.fillna("<MISSING>").astype(str)
            == b.fillna("<MISSING>").astype(str)
        ).all(), f"Pilot mismatch: {col}"

print("Reused pilot records verified: 51/51")

# ------------------------------------------------------------
# 7. Independently recompute property preservation
# ------------------------------------------------------------

print("\n[6] Recomputing property preservation")

recomputed = {}

recomputed["resolution_preserved"] = (
    numeric(results["original_width"])
    == numeric(results["encoded_width"])
) & (
    numeric(results["original_height"])
    == numeric(results["encoded_height"])
)

recomputed["avg_fps_preserved"] = (
    numeric(results["encoded_avg_fps"])
    - numeric(results["original_avg_fps"])
).abs().le(0.001)

recomputed["nominal_fps_preserved"] = (
    numeric(results["encoded_nominal_fps"])
    - numeric(results["original_nominal_fps"])
).abs().le(0.001)

recomputed["frame_count_preserved"] = (
    numeric(results["original_decoded_frame_count"])
    == numeric(results["encoded_decoded_frame_count"])
)

recomputed["video_duration_preserved"] = (
    numeric(results["encoded_video_duration"])
    - numeric(results["original_video_duration"])
).abs().le(1e-9)

recomputed["target_video_codec_ok"] = (
    results["encoded_video_codec"].eq("h264")
)

recomputed["target_audio_codec_ok"] = (
    results["encoded_audio_codec"].eq("aac")
)

recomputed["target_audio_rate_ok"] = (
    numeric(results["encoded_audio_sample_rate"])
    .eq(16000)
)

recomputed["target_audio_channels_ok"] = (
    numeric(results["encoded_audio_channels"])
    .eq(1)
)

recomputed["target_pixel_format_ok"] = (
    results["encoded_pixel_format"].eq("yuv420p")
)

recomputed["target_configuration_ok"] = (
    pd.DataFrame({
        key: value
        for key, value in recomputed.items()
        if key.startswith("target_")
    }).all(axis=1)
)

for field, values in recomputed.items():

    assert values.notna().all()

    if field in results.columns:

        assert (
            values == true_mask(results[field])
        ).all(), f"Saved flag mismatch: {field}"

    assert values.all(), (
        f"Unexpected property difference: {field}"
    )

    print(
        f"{field}: "
        f"{int(values.sum())}/{TOTAL_EXPECTED}"
    )

# ------------------------------------------------------------
# 8. Recompute property summary by partition
# ------------------------------------------------------------

property_rows = []

for partition in [
    "validation",
    "test",
    "all"
]:

    mask = (
        pd.Series(True, index=results.index)
        if partition == "all"
        else results["split"].eq(partition)
    )

    for field, values in recomputed.items():

        selected = values.loc[mask]

        property_rows.append({
            "partition": partition,
            "property": field,
            "matched": int(selected.sum()),
            "changed": int((~selected).sum()),
            "unknown": int(selected.isna().sum()),
            "total": len(selected),
            "matched_percent": (
                100 * selected.mean()
            )
        })

property_summary = pd.DataFrame(
    property_rows
)

saved_property = pd.read_csv(
    AUDIT_DIR /
    "R16A3C_Property_Summary.csv"
)

assert len(saved_property) == 30

assert not saved_property.duplicated(
    ["partition", "property"]
).any()

property_check = saved_property.merge(
    property_summary,
    on=["partition", "property"],
    suffixes=("_saved", "_verified"),
    validate="one_to_one"
)

assert len(property_check) == len(saved_property)

for col in [
    "matched",
    "changed",
    "unknown",
    "total",
    "matched_percent"
]:

    assert_numeric_equal(
        property_check[f"{col}_saved"],
        property_check[f"{col}_verified"],
        col
    )

# ------------------------------------------------------------
# 9. Recompute numerical differences from raw values
# ------------------------------------------------------------

print("\n[7] Recomputing numerical differences")

FIELD_MAP = {
    "avg_fps_difference": "avg_fps",
    "nominal_fps_difference": "nominal_fps",
    "frame_count_difference": "decoded_frame_count",
    "video_duration_difference": "video_duration",
    "audio_duration_difference": "audio_duration",
    "container_duration_difference": "container_duration"
}

difference_values = {}

for difference_name, raw_name in FIELD_MAP.items():

    original = numeric(
        results[f"original_{raw_name}"]
    )

    encoded = numeric(
        results[f"encoded_{raw_name}"]
    )

    assert original.notna().all()
    assert encoded.notna().all()

    values = encoded - original

    assert_numeric_equal(
        values,
        numeric(results[difference_name]),
        difference_name
    )

    difference_values[difference_name] = values

difference_rows = []

for partition in [
    "validation",
    "test",
    "all"
]:

    mask = (
        pd.Series(True, index=results.index)
        if partition == "all"
        else results["split"].eq(partition)
    )

    for field, values in difference_values.items():

        selected = values.loc[mask]
        absolute = selected.abs()

        difference_rows.append({
            "partition": partition,
            "property": field,
            "available": len(selected),
            "missing": int(selected.isna().sum()),
            "mean_signed_difference": selected.mean(),
            "mean_absolute_difference": absolute.mean(),
            "median_absolute_difference": absolute.median(),
            "p95_absolute_difference": absolute.quantile(0.95),
            "p99_absolute_difference": absolute.quantile(0.99),
            "max_absolute_difference": absolute.max(),
            "min_signed_difference": selected.min(),
            "max_signed_difference": selected.max(),
            "nonzero_count": int(
                absolute.gt(1e-9).sum()
            )
        })

difference_summary = pd.DataFrame(
    difference_rows
)

saved_difference = pd.read_csv(
    AUDIT_DIR /
    "R16A3C_Difference_Summary.csv"
)

assert len(saved_difference) == 18

difference_check = saved_difference.merge(
    difference_summary,
    on=["partition", "property"],
    suffixes=("_saved", "_verified"),
    validate="one_to_one"
)

assert len(difference_check) == 18

for col in difference_summary.columns:

    if col in ["partition", "property"]:
        continue

    assert_numeric_equal(
        difference_check[f"{col}_saved"],
        difference_check[f"{col}_verified"],
        col
    )

overall = difference_summary.loc[
    difference_summary["partition"].eq("all")
].copy()

print(overall.to_string(index=False))

# ------------------------------------------------------------
# 10. Verify zero changed video properties
# ------------------------------------------------------------

print("\n[8] Changed video property verification")

changed = pd.read_csv(
    AUDIT_DIR /
    "R16A3C_Changed_Video_Properties.csv"
)

assert len(changed) == 0

assert report[
    "changed_or_unknown_video_properties"
] == 0

for field in [
    "avg_fps_difference",
    "nominal_fps_difference",
    "frame_count_difference",
    "video_duration_difference"
]:

    assert difference_values[field].abs().le(
        1e-9
    ).all()

print("Changed resolution records: 0")
print("Changed frame-rate records: 0")
print("Changed decoded frame counts: 0")
print("Changed video durations: 0")

# ------------------------------------------------------------
# 11. Generate publication-ready summary table
# ------------------------------------------------------------

print("\n[9] Generating publication-ready evidence")

DISPLAY_MAP = {
    "avg_fps_difference":
        ("Average frame rate", "fps", 1),

    "nominal_fps_difference":
        ("Nominal frame rate", "fps", 1),

    "frame_count_difference":
        ("Decoded frame count", "frames", 1),

    "video_duration_difference":
        ("Video duration", "ms", 1000),

    "audio_duration_difference":
        ("Audio duration", "ms", 1000),

    "container_duration_difference":
        ("Container duration", "ms", 1000)
}

publication_rows = []

for _, row in overall.iterrows():

    name, unit, scale = DISPLAY_MAP[
        row["property"]
    ]

    publication_rows.append({
        "Media property": name,
        "Unit": unit,
        "Videos audited": int(row["available"]),
        "Mean absolute difference": round(
            row["mean_absolute_difference"] * scale,
            6
        ),
        "Median absolute difference": round(
            row["median_absolute_difference"] * scale,
            6
        ),
        "95th percentile absolute difference": round(
            row["p95_absolute_difference"] * scale,
            6
        ),
        "Maximum absolute difference": round(
            row["max_absolute_difference"] * scale,
            6
        ),
        "Videos with numerical differences": int(
            row["nonzero_count"]
        )
    })

publication_table = pd.DataFrame(
    publication_rows
)

print(publication_table.to_string(index=False))

# ------------------------------------------------------------
# 12. Save independently verified summaries
# ------------------------------------------------------------

PROPERTY_FILE = (
    AUDIT_DIR /
    "R16A4_Verified_Property_Summary.csv"
)

DIFFERENCE_FILE = (
    AUDIT_DIR /
    "R16A4_Verified_Difference_Summary.csv"
)

PUBLICATION_FILE = (
    AUDIT_DIR /
    "R16A4_Publication_Table.csv"
)

property_summary.to_csv(
    PROPERTY_FILE,
    index=False
)

difference_summary.to_csv(
    DIFFERENCE_FILE,
    index=False
)

publication_table.to_csv(
    PUBLICATION_FILE,
    index=False
)

# ------------------------------------------------------------
# 13. Generate final verification report
# ------------------------------------------------------------

audio_row = overall.loc[
    overall["property"].eq(
        "audio_duration_difference"
    )
].iloc[0]

container_row = overall.loc[
    overall["property"].eq(
        "container_duration_difference"
    )
].iloc[0]

verification_report = {
    "verification_status": "PASSED",
    "audit_type": "reproduced_historical_transformation",
    "total_videos": TOTAL_EXPECTED,
    "validation_videos": 3237,
    "test_videos": 3174,
    "authentic_videos": 144,
    "manipulated_videos": 6267,
    "required_evidence_files_verified": len(REQUIRED),
    "recorded_original_hashes_verified": TOTAL_EXPECTED,
    "original_media_rehashed_in_this_cell": False,
    "missing_records": 0,
    "duplicate_records": 0,
    "partition_mismatches": 0,
    "label_mismatches": 0,
    "pilot_records_verified": 51,
    "successful_audits": TOTAL_EXPECTED,
    "resolution_preserved": TOTAL_EXPECTED,
    "average_frame_rate_preserved": TOTAL_EXPECTED,
    "nominal_frame_rate_preserved": TOTAL_EXPECTED,
    "decoded_frame_count_preserved": TOTAL_EXPECTED,
    "video_duration_preserved": TOTAL_EXPECTED,
    "target_configuration_verified": TOTAL_EXPECTED,
    "audio_duration_mean_absolute_difference_ms":
        float(
            audio_row["mean_absolute_difference"]
            * 1000
        ),
    "audio_duration_max_absolute_difference_ms":
        float(
            audio_row["max_absolute_difference"]
            * 1000
        ),
    "audio_duration_changed_videos":
        int(audio_row["nonzero_count"]),
    "container_duration_mean_absolute_difference_ms":
        float(
            container_row["mean_absolute_difference"]
            * 1000
        ),
    "container_duration_max_absolute_difference_ms":
        float(
            container_row["max_absolute_difference"]
            * 1000
        ),
    "container_duration_changed_videos":
        int(container_row["nonzero_count"]),
    "fps_tolerance": 0.001,
    "numerical_difference_tolerance": 1e-9,
    "historical_code_sha256": code_hash,
    "frozen_split_sha256": sha256_file(SPLIT_FILE),
    "cohort_signature": cohort_signature,
    "ffmpeg_version": signature["ffmpeg_version"],
    "ffprobe_version": signature["ffprobe_version"],
    "encoding_arguments": EXPECTED_ARGS,
    "historical_output_files_directly_verified": False,
    "frame_level_timestamps_verified": False,
    "decoded_pixel_equivalence_verified": False,
    "model_training_performed": False,
    "model_inference_performed": False,
    "existing_results_modified": False,
    "verification_runtime_seconds": time.time() - START
}

VERIFY_REPORT = (
    AUDIT_DIR /
    "R16A4_Final_Verification_Report.json"
)

VERIFY_REPORT.write_text(
    json.dumps(
        verification_report,
        indent=2,
        allow_nan=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("R16A-4 COMPLETED SUCCESSFULLY")
print("=" * 70)

# ============================================================
# R16A-5 — FINAL EVIDENCE PACKAGING
# ============================================================

print("\n" + "=" * 70)
print("R16A-5 — FINAL EVIDENCE PACKAGING")
print("=" * 70)

# ------------------------------------------------------------
# 14. Generate manuscript-ready text
# ------------------------------------------------------------

METHODS_TEXT = (
    "To verify the spatial and temporal properties of "
    "the re-encoded media, we conducted an additional "
    "FFprobe audit on all 3,237 validation and 3,174 "
    "test videos. The original media were recovered "
    "and verified against their recorded SHA-256 "
    "hashes before reproducing the historical "
    "re-encoding procedure using FFmpeg 6.1.1. "
    "Across all 6,411 videos, spatial resolution, "
    "average and nominal frame rates, decoded frame "
    "counts and video-stream duration remained "
    "unchanged. All outputs satisfied the intended "
    "H.264/AAC configuration with YUV420p video "
    "and 16 kHz mono audio. Small differences were "
    "observed in audio and container durations, with "
    f"mean absolute differences of "
    f"{verification_report['audio_duration_mean_absolute_difference_ms']:.3f} "
    "ms and "
    f"{verification_report['container_duration_mean_absolute_difference_ms']:.3f} "
    "ms, respectively. The maximum absolute "
    "differences were "
    f"{verification_report['audio_duration_max_absolute_difference_ms']:.3f} "
    "ms and "
    f"{verification_report['container_duration_max_absolute_difference_ms']:.3f} "
    "ms, respectively. The audit verifies the "
    "reproduced encoding procedure rather than "
    "directly inspecting the historical re-encoded "
    "files. Preservation of these measured properties "
    "does not establish identical frame-level "
    "timestamps or decoded signal characteristics."
)

METHODS_FILE = (
    AUDIT_DIR /
    "R16A5_Manuscript_Methods_Text.txt"
)

METHODS_FILE.write_text(
    METHODS_TEXT,
    encoding="utf-8"
)

REVIEWER_TEXT = (
    "We thank the reviewer for requesting clarification "
    "of the media properties affected by re-encoding. "
    "We conducted an additional FFprobe audit covering "
    "the complete validation and test cohorts "
    "(N = 6,411). All original media matched their "
    "recorded SHA-256 hashes. The historical encoding "
    "procedure was then reproduced using the same "
    "FFmpeg version and encoding arguments. "
    "Spatial resolution, average and nominal frame "
    "rates, decoded frame counts and video-stream "
    "duration were preserved in every video. "
    "The intended H.264/AAC, YUV420p and 16 kHz mono "
    "configuration was also verified for every output. "
    "Minor audio and container duration differences "
    "were observed, with maximum absolute differences "
    "of 60 ms. These findings provide quantitative "
    "evidence about the reproduced transformation. "
    "We acknowledge that the historical re-encoded "
    "files were not directly inspected. No model "
    "retraining, inference or modification of the "
    "existing experimental results was performed."
)

REVIEWER_FILE = (
    AUDIT_DIR /
    "R16A5_Reviewer_Response_Text.txt"
)

REVIEWER_FILE.write_text(
    REVIEWER_TEXT,
    encoding="utf-8"
)

# ------------------------------------------------------------
# 15. Define final evidence archive contents
# ------------------------------------------------------------

archive_files = {
    f"Audit/{name}": AUDIT_DIR / name
    for name in REQUIRED
}

for path in [
    PROPERTY_FILE,
    DIFFERENCE_FILE,
    PUBLICATION_FILE,
    VERIFY_REPORT,
    METHODS_FILE,
    REVIEWER_FILE
]:

    archive_files[f"Audit/{path.name}"] = path

archive_files[
    "Code/Original_Cell56.py"
] = ORIGINAL_CODE

# Include the frozen split as reproducibility evidence.
archive_files[
    f"Data/{SPLIT_FILE.name}"
] = SPLIT_FILE

# ------------------------------------------------------------
# 16. Generate README
# ------------------------------------------------------------

README_TEXT = """
SMD-Net V2 — R16A FFprobe Audit Evidence

Purpose
-------
Verification of spatial and temporal media properties
under the reproduced historical re-encoding procedure.

Cohort
------
Validation: 3,237 videos
Test:       3,174 videos
Total:      6,411 videos

Principal findings
------------------
All 6,411 original media hashes matched.
All 6,411 audits completed successfully.

Preserved properties:
- Spatial resolution
- Average frame rate
- Nominal frame rate
- Decoded frame count
- Video-stream duration

Verified output configuration:
- H.264 video
- AAC audio
- YUV420p pixel format
- 16 kHz mono audio

Audio and container durations showed small differences,
with maximum absolute differences of 60 ms.

Verification scope
------------------
R16A-4 independently recomputed statistics from the
saved per-video FFprobe results and cross-checked the
recorded original-media hash evidence.

It did not repeat media hashing or re-encoding.

This audit verifies reproduced re-encoded files.
Historical output files were not directly inspected.
Frame-level timestamps and decoded signal equivalence
were not established.

No training, inference or threshold optimization
was performed during the FFprobe audit.

Archive scope
-------------
The archive contains numerical evidence, reports,
the frozen split, historical encoding source code,
and proposed manuscript and reviewer-response text.

The R16A audit implementation remains in the Colab
notebook and must be archived with the final code release.

No raw media or model checkpoints are included.

This is an internal revision evidence package.
Review dataset paths, identity metadata and source code
before making the archive publicly available.
""".strip()

README_FILE = (
    AUDIT_DIR /
    "README_R16A.txt"
)

README_FILE.write_text(
    README_TEXT,
    encoding="utf-8"
)

archive_files[
    "README_R16A.txt"
] = README_FILE

# ------------------------------------------------------------
# 17. Generate SHA-256 evidence manifest
# ------------------------------------------------------------

print("\n[1] Generating archive manifest")

manifest_rows = []

for archive_name, source_path in sorted(
    archive_files.items()
):

    assert source_path.is_file()

    manifest_rows.append({
        "archive_path": archive_name,
        "size_bytes": source_path.stat().st_size,
        "sha256": sha256_file(source_path)
    })

manifest_df = pd.DataFrame(
    manifest_rows
)

MANIFEST_FILE = (
    AUDIT_DIR /
    "R16A5_Evidence_Manifest.csv"
)

manifest_df.to_csv(
    MANIFEST_FILE,
    index=False
)

archive_files[
    "R16A5_Evidence_Manifest.csv"
] = MANIFEST_FILE

# ------------------------------------------------------------
# 18. Generate archive summary
# ------------------------------------------------------------

archive_summary = {
    "package": "SMDNet_V2_R16A_FFprobe_Evidence",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "verification_status": "PASSED",
    "total_audited_videos": TOTAL_EXPECTED,
    "validation_videos": 3237,
    "test_videos": 3174,
    "manifest_evidence_files": len(manifest_df),
    "uncompressed_evidence_bytes": int(
        manifest_df["size_bytes"].sum()
    ),
    "raw_media_included": False,
    "model_checkpoints_included": False,
    "historical_output_files_directly_verified": False,
    "audit_implementation_included": False,
    "internal_revision_package": True
}

SUMMARY_FILE = (
    AUDIT_DIR /
    "R16A5_Evidence_Summary.json"
)

SUMMARY_FILE.write_text(
    json.dumps(
        archive_summary,
        indent=2
    ),
    encoding="utf-8"
)

archive_files[
    "R16A5_Evidence_Summary.json"
] = SUMMARY_FILE

# ------------------------------------------------------------
# 19. Create compressed ZIP locally
# ------------------------------------------------------------

print("\n[2] Creating compressed evidence archive")

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

ZIP_NAME = (
    "SMDNet_V2_R16A_FFprobe_Evidence_"
    f"{timestamp}.zip"
)

LOCAL_ZIP = Path("/content") / ZIP_NAME

with zipfile.ZipFile(
    LOCAL_ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=9
) as archive:

    for archive_name, source_path in sorted(
        archive_files.items()
    ):

        archive.write(
            source_path,
            arcname=archive_name
        )

# ------------------------------------------------------------
# 20. Verify ZIP integrity and archived hashes
# ------------------------------------------------------------

print("\n[3] Archive integrity verification")

with zipfile.ZipFile(
    LOCAL_ZIP,
    "r"
) as archive:

    assert archive.testzip() is None

    assert len(archive.namelist()) == len(
        archive_files
    )

    assert set(archive.namelist()) == set(
        archive_files
    )

    archived_manifest = pd.read_csv(
        archive.open(
            "R16A5_Evidence_Manifest.csv"
        )
    )

    assert len(archived_manifest) == len(
        manifest_df
    )

    for _, row in archived_manifest.iterrows():

        content = archive.read(
            row["archive_path"]
        )

        assert len(content) == int(
            row["size_bytes"]
        )

        assert hashlib.sha256(
            content
        ).hexdigest() == row["sha256"]

        print("VERIFIED:", row["archive_path"])

    # Verify the two non-manifest archive entries.
    for name in [
        "R16A5_Evidence_Manifest.csv",
        "R16A5_Evidence_Summary.json"
    ]:

        assert hashlib.sha256(
            archive.read(name)
        ).hexdigest() == sha256_file(
            archive_files[name]
        )

print("\nZIP integrity: PASSED")
print("Archived evidence hashes: VERIFIED")

# ------------------------------------------------------------
# 21. Copy final archive to Google Drive
# ------------------------------------------------------------

print("\n[4] Saving final archive")

zip_size = LOCAL_ZIP.stat().st_size

drive_free = shutil.disk_usage(
    "/content/drive"
).free

assert drive_free > zip_size + 5 * 1024**2, (
    "Insufficient Drive storage. "
    f"Local ZIP remains available: {LOCAL_ZIP}"
)

FINAL_ZIP = OUTPUT_DIR / ZIP_NAME

shutil.copy2(
    LOCAL_ZIP,
    FINAL_ZIP
)

local_hash = sha256_file(LOCAL_ZIP)
final_hash = sha256_file(FINAL_ZIP)

assert local_hash == final_hash

SHA_FILE = OUTPUT_DIR / (
    ZIP_NAME + ".sha256"
)

SHA_FILE.write_text(
    f"{final_hash}  {ZIP_NAME}\n",
    encoding="utf-8"
)

# ------------------------------------------------------------
# 22. Final packaging report
# ------------------------------------------------------------

packaging_report = {
    "status": "COMPLETED",
    "r16a4_verification": "PASSED",
    "r16a5_packaging": "PASSED",
    "archive_path": str(FINAL_ZIP),
    "local_archive_path": str(LOCAL_ZIP),
    "archive_sha256": final_hash,
    "archive_size_bytes": zip_size,
    "archive_size_mib": zip_size / 1024**2,
    "manifest_evidence_files": len(manifest_df),
    "zip_entries": len(archive_files),
    "zip_integrity_verified": True,
    "archived_hashes_verified": True,
    "drive_copy_verified": True,
    "total_audited_videos": TOTAL_EXPECTED,
    "historical_output_files_directly_verified": False,
    "runtime_seconds": time.time() - START
}

PACKAGING_REPORT = (
    OUTPUT_DIR /
    "R16A5_Final_Packaging_Report.json"
)

PACKAGING_REPORT.write_text(
    json.dumps(
        packaging_report,
        indent=2
    ),
    encoding="utf-8"
)

# ------------------------------------------------------------
# 23. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R16A-4 & R16A-5 FINAL SUMMARY")
print("=" * 70)

print("Final evidence verification: PASSED")
print("Cohort completeness: 6411/6411")
print("Recorded original media hashes: VERIFIED")
print("Property summaries: INDEPENDENTLY RECOMPUTED")
print("Historical encoding configuration: VERIFIED")
print("Pilot evidence consistency: VERIFIED")
print("Missing records: 0")
print("Duplicate records: 0")
print("Changed video properties: 0")
print("Target encoding configuration: 6411/6411")

print("\nEvidence packaging: PASSED")
print("Manifest evidence files:", len(manifest_df))
print("ZIP entries:", len(archive_files))
print("ZIP integrity: PASSED")
print("Archived evidence hashes: VERIFIED")
print("Google Drive copy: VERIFIED")

print(
    "ZIP size:",
    f"{zip_size / 1024**2:.3f} MiB"
)

print("ZIP SHA-256:", final_hash)

print("\nFINAL ZIP FILE:")
print(FINAL_ZIP)

print("\nFinal verification report:")
print(VERIFY_REPORT)

print("\nFinal packaging report:")
print(PACKAGING_REPORT)

print("\nModel training performed: NO")
print("Model inference performed: NO")
print("Videos re-encoded in this cell: NO")
print("Existing results modified: NO")

print(
    "\nRuntime:",
    f"{time.time() - START:.2f} seconds"
)

print("\nR16A-4 COMPLETED SUCCESSFULLY")
print("R16A-5 COMPLETED SUCCESSFULLY")
print("COMPLETE R16A FFPROBE AUDIT FINALIZED")

# ------------------------------------------------------------
# 24. Download archive
# ------------------------------------------------------------

from google.colab import files

files.download(str(LOCAL_ZIP))
