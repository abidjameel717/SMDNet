
# ============================================================
# R16A-3C — Full Resumable FFprobe Encoding Property Audit
# ============================================================

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm

import pandas as pd
import numpy as np
import subprocess
import hashlib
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
LOCAL_WORK = Path("/content/R16A_FFprobe_Work")

AUDIT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_WORK.mkdir(parents=True, exist_ok=True)

TOTAL_EXPECTED = 6411
CHECKPOINT_INTERVAL = 50
BATCH_SIZE = 100

CPU_COUNT = os.cpu_count() or 2
WORKERS = min(4, CPU_COUNT)

print("=" * 70)
print("R16A-3C — FULL RESUMABLE FFPROBE AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. Verify pilot functions are available
# ------------------------------------------------------------

required_functions = [
    "audit_video",
    "probe_media",
    "safe_float",
    "safe_int",
    "parse_rate",
    "difference",
    "equal_if_known",
    "close_if_known"
]

missing_functions = [
    name for name in required_functions
    if not callable(globals().get(name))
]

assert not missing_functions, (
    "Pilot functions missing: "
    + str(missing_functions)
    + ". Restore the R16A-3B definitions first."
)

# ------------------------------------------------------------
# 2. Verify environment and historical configuration
# ------------------------------------------------------------

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

assert FFMPEG and FFPROBE

ffmpeg_version = subprocess.check_output(
    [FFMPEG, "-version"],
    text=True
).splitlines()[0]

ffprobe_version = subprocess.check_output(
    [FFPROBE, "-version"],
    text=True
).splitlines()[0]

ORIGINAL_CODE = (
    REVISION / "Code" / "Original_Cell56.py"
)

code_hash = hashlib.sha256(
    ORIGINAL_CODE.read_bytes()
).hexdigest()

assert code_hash == (
    "3a0c4dc14a3c91d41b0cbc716b005db192047c6f71db6f3517665715a92fdcbe"
)

assert "6.1.1-3ubuntu5" in ffmpeg_version

EXPECTED_ENCODING_ARGS = [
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

assert ENCODING_ARGS == EXPECTED_ENCODING_ARGS
assert FPS_TOLERANCE == 0.001

print("\n[1] Environment verification")
print(ffmpeg_version)
print(ffprobe_version)
print("Historical encoding configuration: VERIFIED")
print("Available CPUs:", CPU_COUNT)
print("Parallel workers:", WORKERS)

# ------------------------------------------------------------
# 3. Load verified original media manifest
# ------------------------------------------------------------

MANIFEST = (
    LOCAL_WORK / "R16A_Verified_Media_Manifest.csv"
)

assert MANIFEST.is_file(), (
    "Verified local manifest missing. "
    "Rerun R16A-3A after a runtime reset."
)

df = pd.read_csv(MANIFEST)

assert len(df) == TOTAL_EXPECTED
assert df["relative_path"].is_unique
assert df["hash_match"].astype(str).str.lower().eq("true").all()

assert (df["split"] == "validation").sum() == 3237
assert (df["split"] == "test").sum() == 3174

missing_media = [
    p for p in df["recovered_path"]
    if not Path(p).is_file()
]

assert not missing_media, (
    f"Missing original media: {len(missing_media)}"
)

print("\n[2] Verified original media:", len(df))

# ------------------------------------------------------------
# 4. Define audit output files
# ------------------------------------------------------------

PILOT_CSV = (
    AUDIT_DIR /
    "R16A3B_Pilot_FFprobe_Results.csv"
)

PILOT_REPORT = (
    AUDIT_DIR /
    "R16A3B_Pilot_Audit_Report.json"
)

PROGRESS_CSV = (
    AUDIT_DIR /
    "R16A3C_Full_Audit_Progress.csv"
)

FINAL_CSV = (
    AUDIT_DIR /
    "R16A3C_Full_FFprobe_Results.csv"
)

SIGNATURE_FILE = (
    AUDIT_DIR /
    "R16A3C_Run_Signature.json"
)

REPORT_FILE = (
    AUDIT_DIR /
    "R16A3C_Full_Audit_Report.json"
)

FAILURE_CSV = (
    AUDIT_DIR /
    "R16A3C_Audit_Failures.csv"
)

# ------------------------------------------------------------
# 5. Verify audit reproducibility signature
# ------------------------------------------------------------

cohort_signature = hashlib.sha256(
    df[
        ["relative_path", "actual_sha256", "split"]
    ]
    .sort_values("relative_path")
    .to_csv(index=False)
    .encode("utf-8")
).hexdigest()

signature = {
    "audit_type": "reproduced_historical_transformation",
    "total_expected": TOTAL_EXPECTED,
    "cohort_signature": cohort_signature,
    "historical_code_sha256": code_hash,
    "ffmpeg_version": ffmpeg_version,
    "ffprobe_version": ffprobe_version,
    "encoding_arguments": ENCODING_ARGS,
    "fps_tolerance": FPS_TOLERANCE,
    "frame_count_method": "ffprobe_count_frames"
}

if SIGNATURE_FILE.is_file():

    previous_signature = json.loads(
        SIGNATURE_FILE.read_text()
    )

    assert previous_signature == signature, (
        "Audit signature mismatch. "
        "Do not combine incompatible audit runs."
    )

    print("\nExisting audit signature: VERIFIED")

else:

    SIGNATURE_FILE.write_text(
        json.dumps(signature, indent=2)
    )

    print("\nNew audit signature saved.")

# ------------------------------------------------------------
# 6. Validate pilot evidence
# ------------------------------------------------------------

assert PILOT_CSV.is_file()
assert PILOT_REPORT.is_file()

pilot_report = json.loads(
    PILOT_REPORT.read_text()
)

assert pilot_report["historical_code_sha256"] == code_hash
assert pilot_report["encoding_arguments"] == ENCODING_ARGS
assert pilot_report["ffmpeg_version"] == ffmpeg_version
assert pilot_report["ffprobe_version"] == ffprobe_version
assert pilot_report["fps_tolerance"] == FPS_TOLERANCE
assert pilot_report["failed_audits"] == 0

pilot = pd.read_csv(PILOT_CSV)

assert len(pilot) == pilot_report["pilot_videos"]
assert pilot["relative_path"].is_unique

assert pilot["audit_success"].astype(
    str
).str.lower().eq("true").all()

assert pilot["target_configuration_ok"].astype(
    str
).str.lower().eq("true").all()

assert set(pilot["relative_path"]).issubset(
    set(df["relative_path"])
)

print("\n[3] Reusable pilot results:", len(pilot))

# ------------------------------------------------------------
# 7. Resume existing progress
# ------------------------------------------------------------

def is_true(value):

    return str(value).strip().lower() == "true"


completed = {}

# Import verified pilot records
for record in pilot.to_dict("records"):

    record["audit_origin"] = "R16A3B_pilot"

    completed[record["relative_path"]] = record

# Import previous full audit checkpoints
if PROGRESS_CSV.is_file():

    previous = pd.read_csv(PROGRESS_CSV)

    assert previous["relative_path"].is_unique

    assert set(previous["relative_path"]).issubset(
        set(df["relative_path"])
    )

    for record in previous.to_dict("records"):

        if (
            is_true(record.get("audit_success"))
            and is_true(
                record.get("target_configuration_ok")
            )
        ):

            completed[
                record["relative_path"]
            ] = record

    print("Previous checkpoint: FOUND")

else:

    print("Previous checkpoint: NONE")

initial_completed = len(completed)

pending_df = df.loc[
    ~df["relative_path"].isin(completed)
].copy()

pending_df = pending_df.sort_values(
    ["split", "relative_path"]
).reset_index(drop=True)

print("\n[4] Audit progress")
print("Total required:", TOTAL_EXPECTED)
print("Already completed:", initial_completed)
print("Remaining:", len(pending_df))

# ------------------------------------------------------------
# 8. Verify Google Drive storage
# ------------------------------------------------------------

drive_free = shutil.disk_usage(
    "/content/drive"
).free / 1024**2

local_free = shutil.disk_usage(
    "/content"
).free / 1024**3

print("\n[5] Available storage")
print(f"Google Drive: {drive_free:.2f} MiB")
print(f"Colab local: {local_free:.2f} GiB")

assert drive_free > 25, (
    "Insufficient Drive storage for audit checkpoints."
)

# ------------------------------------------------------------
# 9. Atomic checkpoint function
# ------------------------------------------------------------

def save_checkpoint():

    progress = pd.DataFrame(
        list(completed.values())
    )

    progress = progress.sort_values(
        ["split", "relative_path"]
    )

    assert progress["relative_path"].is_unique

    temp_path = PROGRESS_CSV.with_suffix(
        ".tmp"
    )

    progress.to_csv(
        temp_path,
        index=False
    )

    os.replace(
        temp_path,
        PROGRESS_CSV
    )


save_checkpoint()

# ------------------------------------------------------------
# 10. Full resumable audit
# ------------------------------------------------------------

print("\n[6] Running full FFprobe audit")

pending_records = pending_df.to_dict(
    "records"
)

failures = []
new_successes = 0
processed_this_session = 0

try:

    with ThreadPoolExecutor(
        max_workers=WORKERS
    ) as executor:

        with tqdm(
            total=TOTAL_EXPECTED,
            initial=initial_completed,
            desc="Full FFprobe audit",
            unit="video"
        ) as progress_bar:

            for start_idx in range(
                0,
                len(pending_records),
                BATCH_SIZE
            ):

                batch = pending_records[
                    start_idx:
                    start_idx + BATCH_SIZE
                ]

                futures = {
                    executor.submit(
                        audit_video,
                        record
                    ): record
                    for record in batch
                }

                for future in as_completed(
                    futures
                ):

                    record = futures[future]

                    try:

                        result = future.result()

                    except Exception as exc:

                        result = {
                            "split": record["split"],
                            "relative_path": record[
                                "relative_path"
                            ],
                            "audit_success": False,
                            "error": str(exc)
                        }

                    result["audit_origin"] = (
                        "R16A3C_full_audit"
                    )

                    processed_this_session += 1

                    if (
                        is_true(
                            result.get("audit_success")
                        )
                        and is_true(
                            result.get(
                                "target_configuration_ok"
                            )
                        )
                    ):

                        completed[
                            result["relative_path"]
                        ] = result

                        new_successes += 1

                    else:

                        failures.append(result)

                    progress_bar.update(1)

                    progress_bar.set_postfix({
                        "verified": len(completed),
                        "failed": len(failures)
                    })

                    if (
                        processed_this_session
                        % CHECKPOINT_INTERVAL == 0
                    ):

                        save_checkpoint()

                        if failures:

                            pd.DataFrame(
                                failures
                            ).to_csv(
                                FAILURE_CSV,
                                index=False
                            )

                # Save at the end of each batch
                save_checkpoint()

                if failures:

                    pd.DataFrame(
                        failures
                    ).to_csv(
                        FAILURE_CSV,
                        index=False
                    )

except KeyboardInterrupt:

    print("\nAudit interrupted by user.")
    print("Saving completed results...")

finally:

    save_checkpoint()

    if failures:

        pd.DataFrame(
            failures
        ).to_csv(
            FAILURE_CSV,
            index=False
        )

# ------------------------------------------------------------
# 11. Validate completed records
# ------------------------------------------------------------

results_df = pd.DataFrame(
    list(completed.values())
)

results_df = results_df.sort_values(
    ["split", "relative_path"]
).reset_index(drop=True)

assert results_df["relative_path"].is_unique

expected_paths = set(
    df["relative_path"]
)

completed_paths = set(
    results_df["relative_path"]
)

remaining_paths = (
    expected_paths - completed_paths
)

completed_count = len(results_df)

complete = (
    completed_count == TOTAL_EXPECTED
    and not remaining_paths
)

print("\n[7] Audit completeness")

print("Successful records:", completed_count)
print("Remaining records:", len(remaining_paths))
print("Failures this session:", len(failures))

# ------------------------------------------------------------
# 12. Summarize verified properties
# ------------------------------------------------------------

comparison_fields = [
    "resolution_preserved",
    "avg_fps_preserved",
    "nominal_fps_preserved",
    "frame_count_preserved",
    "target_video_codec_ok",
    "target_audio_codec_ok",
    "target_audio_rate_ok",
    "target_audio_channels_ok",
    "target_pixel_format_ok",
    "target_configuration_ok"
]

summary_rows = []

for partition in [
    "validation",
    "test",
    "all"
]:

    subset = (
        results_df
        if partition == "all"
        else results_df.loc[
            results_df["split"] == partition
        ]
    )

    for field in comparison_fields:

        values = subset[field]

        normalized = (
            values.astype(str)
            .str.strip()
            .str.lower()
        )

        matched = int(
            normalized.eq("true").sum()
        )

        changed = int(
            normalized.eq("false").sum()
        )

        unknown = (
            len(values) - matched - changed
        )

        summary_rows.append({
            "partition": partition,
            "property": field,
            "matched": matched,
            "changed": changed,
            "unknown": unknown,
            "total": len(values),
            "matched_percent": (
                100 * matched / len(values)
                if len(values) else None
            )
        })

property_summary = pd.DataFrame(
    summary_rows
)

print("\n[8] Overall property preservation")

print(
    property_summary.loc[
        property_summary["partition"] == "all"
    ].to_string(index=False)
)

property_summary.to_csv(
    AUDIT_DIR /
    "R16A3C_Property_Summary.csv",
    index=False
)

# ------------------------------------------------------------
# 13. Numerical difference summary
# ------------------------------------------------------------

difference_fields = [
    "avg_fps_difference",
    "nominal_fps_difference",
    "frame_count_difference",
    "video_duration_difference",
    "audio_duration_difference",
    "container_duration_difference"
]

difference_rows = []

for partition in [
    "validation",
    "test",
    "all"
]:

    subset = (
        results_df
        if partition == "all"
        else results_df.loc[
            results_df["split"] == partition
        ]
    )

    for field in difference_fields:

        values = pd.to_numeric(
            subset[field],
            errors="coerce"
        ).dropna()

        absolute = values.abs()

        difference_rows.append({
            "partition": partition,
            "property": field,
            "available": len(values),
            "missing": len(subset) - len(values),
            "mean_signed_difference": values.mean(),
            "mean_absolute_difference": absolute.mean(),
            "median_absolute_difference": absolute.median(),
            "p95_absolute_difference": absolute.quantile(0.95),
            "p99_absolute_difference": absolute.quantile(0.99),
            "max_absolute_difference": absolute.max(),
            "min_signed_difference": values.min(),
            "max_signed_difference": values.max(),
            "nonzero_count": int(
                absolute.gt(1e-9).sum()
            )
        })

difference_summary = pd.DataFrame(
    difference_rows
)

print("\n[9] Numerical differences")

print(
    difference_summary.loc[
        difference_summary["partition"] == "all"
    ].to_string(index=False)
)

difference_summary.to_csv(
    AUDIT_DIR /
    "R16A3C_Difference_Summary.csv",
    index=False
)

# ------------------------------------------------------------
# 14. Identify changed or unknown video properties
# ------------------------------------------------------------

changed_mask = pd.Series(
    False,
    index=results_df.index
)

for field in [
    "resolution_preserved",
    "avg_fps_preserved",
    "nominal_fps_preserved",
    "frame_count_preserved"
]:

    changed_mask |= ~(
        results_df[field]
        .astype(str)
        .str.lower()
        .eq("true")
    )

changed_df = results_df.loc[
    changed_mask
].copy()

changed_df.to_csv(
    AUDIT_DIR /
    "R16A3C_Changed_Video_Properties.csv",
    index=False
)

print("\n[10] Changed or unknown video properties")
print("Affected videos:", len(changed_df))

# ------------------------------------------------------------
# 15. Save final results only when complete
# ------------------------------------------------------------

if complete:

    results_df.to_csv(
        FINAL_CSV,
        index=False
    )

    print("\nFinal complete results saved:")
    print(FINAL_CSV)

else:

    print("\nAudit incomplete.")
    print("Rerun this cell to process remaining videos.")

# ------------------------------------------------------------
# 16. Save final audit report
# ------------------------------------------------------------

runtime = time.time() - START

report = {
    **signature,
    "pilot_records_reused": int(len(pilot)),
    "completed_at_session_start": initial_completed,
    "new_successes_this_session": new_successes,
    "processed_this_session": processed_this_session,
    "successful_audits": completed_count,
    "remaining_audits": len(remaining_paths),
    "failures_this_session": len(failures),
    "complete": complete,
    "changed_or_unknown_video_properties": int(
        len(changed_df)
    ),
    "validation_completed": int(
        (results_df["split"] == "validation").sum()
    ),
    "test_completed": int(
        (results_df["split"] == "test").sum()
    ),
    "workers": WORKERS,
    "session_runtime_seconds": runtime,
    "historical_output_files_directly_verified": False,
    "model_training_performed": False,
    "model_inference_performed": False,
    "existing_results_modified": False
}

REPORT_FILE.write_text(
    json.dumps(report, indent=2)
)

# ------------------------------------------------------------
# 17. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R16A-3C SUMMARY")
print("=" * 70)

print("Total expected:", TOTAL_EXPECTED)
print("Pilot records reused:", len(pilot))
print("Completed at session start:", initial_completed)
print("New successful audits:", new_successes)
print("Total successful audits:", completed_count)
print("Remaining:", len(remaining_paths))
print("Failures this session:", len(failures))

print(
    "Validation completed:",
    report["validation_completed"]
)

print(
    "Test completed:",
    report["test_completed"]
)

print(
    "Changed or unknown video properties:",
    len(changed_df)
)

print("Model training performed: NO")
print("Model inference performed: NO")
print("Existing experimental results modified: NO")
print("Historical output files directly verified: NO")

print("Progress file:", PROGRESS_CSV)
print("Audit report:", REPORT_FILE)

print(
    f"Session runtime: {runtime / 60:.2f} minutes"
)

if complete:

    print("\nALL 6,411 VIDEOS AUDITED SUCCESSFULLY")
    print("R16A-3C COMPLETED SUCCESSFULLY")

else:

    print("\nR16A-3C PARTIALLY COMPLETED")
    print("RERUN THIS CELL TO RESUME")
