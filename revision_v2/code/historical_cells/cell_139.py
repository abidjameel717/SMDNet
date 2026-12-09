
# ============================================================
# R16A-3B — Pilot FFprobe Encoding Property Audit
# ============================================================

from pathlib import Path
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

import pandas as pd
import numpy as np
import subprocess
import tempfile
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

SEED = 42
FPS_TOLERANCE = 0.001

print("=" * 70)
print("R16A-3B — PILOT FFPROBE AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. Load verified media manifest
# ------------------------------------------------------------

MANIFEST = (
    LOCAL_WORK / "R16A_Verified_Media_Manifest.csv"
)

assert MANIFEST.is_file(), (
    "Run R16A-3A before this cell."
)

df = pd.read_csv(MANIFEST)

assert len(df) == 6411
assert df["relative_path"].is_unique
assert df["hash_match"].astype(str).str.lower().eq("true").all()

print("\n[1] Verified media cohort:", len(df))

# ------------------------------------------------------------
# 2. Verify historical FFmpeg configuration
# ------------------------------------------------------------

ORIGINAL_CODE = (
    REVISION / "Code" / "Original_Cell56.py"
)

expected_code_hash = (
    "3a0c4dc14a3c91d41b0cbc716b005db192047c6f71db6f3517665715a92fdcbe"
)

actual_code_hash = hashlib.sha256(
    ORIGINAL_CODE.read_bytes()
).hexdigest()

assert actual_code_hash == expected_code_hash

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

print("\n[2] Encoding environment")
print(ffmpeg_version)
print(ffprobe_version)

assert "6.1.1-3ubuntu5" in ffmpeg_version, (
    "FFmpeg version differs from historical environment."
)

ENCODING_ARGS = [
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

print("Historical code hash: VERIFIED")
print("Encoding arguments:", " ".join(ENCODING_ARGS))

# ------------------------------------------------------------
# 3. Select representative pilot videos
# ------------------------------------------------------------

print("\n[3] Selecting pilot cohort")

pilot_parts = []

# Cover each distinct combination of media properties
group_columns = [
    "split",
    "binary_label",
    "video_codec",
    "fps",
    "resolution",
    "audio_codec",
    "audio_sample_rate",
    "audio_channels"
]

for _, group in df.groupby(
    group_columns,
    dropna=False
):

    pilot_parts.append(
        group.sample(
            n=min(2, len(group)),
            random_state=SEED
        )
    )

# Ensure all available manipulation categories
# are represented in each partition
for _, group in df.groupby(
    ["split", "category_inventory"],
    dropna=False
):

    pilot_parts.append(
        group.sample(
            n=min(2, len(group)),
            random_state=SEED
        )
    )

pilot_df = (
    pd.concat(pilot_parts)
    .drop_duplicates("relative_path")
    .sort_values(["split", "relative_path"])
    .reset_index(drop=True)
)

print("Pilot videos:", len(pilot_df))

print("\nPilot partition and class counts:")
print(pd.crosstab(
    pilot_df["split"],
    pilot_df["binary_label"],
    margins=True
))

print("\nPilot frame-rate coverage:")
print(pilot_df["fps"].value_counts().sort_index())

print("\nPilot resolution coverage:")
print(pilot_df["resolution"].value_counts())

print("\nPilot video codec coverage:")
print(pilot_df["video_codec"].value_counts())

# ------------------------------------------------------------
# 4. Utility functions
# ------------------------------------------------------------

def safe_float(value):

    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def safe_int(value):

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_rate(value):

    try:
        rate = Fraction(str(value))
        return float(rate) if rate > 0 else None
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def difference(original, encoded):

    if original is None or encoded is None:
        return None

    return encoded - original


def equal_if_known(original, encoded):

    if original is None or encoded is None:
        return None

    return original == encoded


def close_if_known(original, encoded, tolerance):

    if original is None or encoded is None:
        return None

    return abs(encoded - original) <= tolerance


# ------------------------------------------------------------
# 5. Extract detailed FFprobe properties
# ------------------------------------------------------------

def probe_media(path):

    cmd = [
        FFPROBE,
        "-v", "error",
        "-count_frames",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path)
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        timeout=180
    )

    if result.stderr.strip():
        raise RuntimeError(result.stderr[-1000:])

    info = json.loads(result.stdout)

    videos = [
        s for s in info.get("streams", [])
        if s.get("codec_type") == "video"
    ]

    audios = [
        s for s in info.get("streams", [])
        if s.get("codec_type") == "audio"
    ]

    if not videos or not audios:
        raise RuntimeError("Required media stream missing.")

    v = videos[0]
    a = audios[0]
    fmt = info.get("format", {})

    return {
        "video_codec": v.get("codec_name"),
        "width": safe_int(v.get("width")),
        "height": safe_int(v.get("height")),

        "avg_frame_rate_raw": v.get("avg_frame_rate"),
        "r_frame_rate_raw": v.get("r_frame_rate"),

        "avg_fps": parse_rate(v.get("avg_frame_rate")),
        "nominal_fps": parse_rate(v.get("r_frame_rate")),

        "declared_frame_count": safe_int(
            v.get("nb_frames")
        ),

        "decoded_frame_count": safe_int(
            v.get("nb_read_frames")
        ),

        "video_duration": safe_float(
            v.get("duration")
        ),

        "audio_duration": safe_float(
            a.get("duration")
        ),

        "container_duration": safe_float(
            fmt.get("duration")
        ),

        "video_start_time": safe_float(
            v.get("start_time")
        ),

        "audio_start_time": safe_float(
            a.get("start_time")
        ),

        "pixel_format": v.get("pix_fmt"),
        "video_time_base": v.get("time_base"),

        "audio_codec": a.get("codec_name"),

        "audio_sample_rate": safe_int(
            a.get("sample_rate")
        ),

        "audio_channels": safe_int(
            a.get("channels")
        ),

        "audio_bit_rate": safe_int(
            a.get("bit_rate")
        ),

        "video_bit_rate": safe_int(
            v.get("bit_rate")
        ),

        "sample_aspect_ratio": v.get(
            "sample_aspect_ratio"
        ),

        "display_aspect_ratio": v.get(
            "display_aspect_ratio"
        ),

        "video_stream_count": len(videos),
        "audio_stream_count": len(audios),

        "file_size_bytes": Path(path).stat().st_size
    }


# ------------------------------------------------------------
# 6. Compare original and re-encoded media
# ------------------------------------------------------------

def audit_video(record):

    result = {
        "split": record["split"],
        "binary_label": record["binary_label"],
        "category": record["category_inventory"],
        "relative_path": record["relative_path"],
        "audit_type": "reproduced_historical_transformation",
        "audit_success": False,
        "error": ""
    }

    try:

        src = Path(record["recovered_path"])

        assert src.is_file()

        # Temporary directory is automatically cleaned.
        with tempfile.TemporaryDirectory(
            prefix="r16a_",
            dir=LOCAL_WORK
        ) as temp_dir:

            dst = Path(temp_dir) / "normalized.mp4"

            original = probe_media(src)

            cmd = [
                FFMPEG,
                "-y",
                "-v", "error",
                "-i", str(src)
            ] + ENCODING_ARGS + [str(dst)]

            encode_result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=300
            )

            if encode_result.stderr.strip():
                raise RuntimeError(
                    encode_result.stderr[-1000:]
                )

            encoded = probe_media(dst)

            for key, value in original.items():
                result[f"original_{key}"] = value

            for key, value in encoded.items():
                result[f"encoded_{key}"] = value

            # Resolution comparison
            dimensions = [
                original["width"],
                original["height"],
                encoded["width"],
                encoded["height"]
            ]

            result["resolution_preserved"] = (
                (
                    original["width"] == encoded["width"]
                    and
                    original["height"] == encoded["height"]
                )
                if all(x is not None for x in dimensions)
                else None
            )

            # Frame-rate comparisons
            result["avg_fps_difference"] = difference(
                original["avg_fps"],
                encoded["avg_fps"]
            )

            result["avg_fps_preserved"] = close_if_known(
                original["avg_fps"],
                encoded["avg_fps"],
                FPS_TOLERANCE
            )

            result["nominal_fps_difference"] = difference(
                original["nominal_fps"],
                encoded["nominal_fps"]
            )

            result["nominal_fps_preserved"] = close_if_known(
                original["nominal_fps"],
                encoded["nominal_fps"],
                FPS_TOLERANCE
            )

            # Actual decoded frame counts
            result["frame_count_difference"] = difference(
                original["decoded_frame_count"],
                encoded["decoded_frame_count"]
            )

            result["frame_count_preserved"] = equal_if_known(
                original["decoded_frame_count"],
                encoded["decoded_frame_count"]
            )

            # Duration differences in seconds
            for field in [
                "video_duration",
                "audio_duration",
                "container_duration"
            ]:

                result[f"{field}_difference"] = difference(
                    original[field],
                    encoded[field]
                )

            # Intended output configuration
            result["target_video_codec_ok"] = (
                encoded["video_codec"] == "h264"
            )

            result["target_audio_codec_ok"] = (
                encoded["audio_codec"] == "aac"
            )

            result["target_audio_rate_ok"] = (
                encoded["audio_sample_rate"] == 16000
            )

            result["target_audio_channels_ok"] = (
                encoded["audio_channels"] == 1
            )

            result["target_pixel_format_ok"] = (
                encoded["pixel_format"] == "yuv420p"
            )

            result["target_configuration_ok"] = all(
                result[k] for k in [
                    "target_video_codec_ok",
                    "target_audio_codec_ok",
                    "target_audio_rate_ok",
                    "target_audio_channels_ok",
                    "target_pixel_format_ok"
                ]
            )

            result["audit_success"] = True

    except Exception as exc:

        result["error"] = str(exc)[-1500:]

    return result


# ------------------------------------------------------------
# 7. Run pilot audit
# ------------------------------------------------------------

print("\n[4] Running pilot FFprobe audit")

WORKERS = min(2, os.cpu_count() or 1)

records = pilot_df.to_dict("records")

with ThreadPoolExecutor(
    max_workers=WORKERS
) as executor:

    results = list(
        tqdm(
            executor.map(audit_video, records),
            total=len(records),
            desc="Pilot encoding and FFprobe"
        )
    )

results_df = pd.DataFrame(results)

success_df = results_df[
    results_df["audit_success"]
].copy()

success_count = len(success_df)
failure_count = len(results_df) - success_count

print("\nSuccessful audits:", success_count)
print("Failed audits:", failure_count)

# ------------------------------------------------------------
# 8. Save pilot evidence
# ------------------------------------------------------------

PILOT_CSV = (
    AUDIT_DIR /
    "R16A3B_Pilot_FFprobe_Results.csv"
)

results_df.to_csv(PILOT_CSV, index=False)

if failure_count:

    failure_path = (
        AUDIT_DIR /
        "R16A3B_Pilot_Failures.csv"
    )

    results_df.loc[
        ~results_df["audit_success"]
    ].to_csv(failure_path, index=False)

    print("Failure report:", failure_path)

assert success_count > 0, "No successful pilot audits."

# ------------------------------------------------------------
# 9. Summarize property preservation
# ------------------------------------------------------------

print("\n[5] Property preservation")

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

for field in comparison_fields:

    values = success_df[field]

    matched = int(values.eq(True).sum())
    changed = int(values.eq(False).sum())
    unknown = int(values.isna().sum())

    summary_rows.append({
        "property": field,
        "matched": matched,
        "changed": changed,
        "unknown": unknown,
        "total": len(values)
    })

property_summary = pd.DataFrame(summary_rows)

print(property_summary.to_string(index=False))

# ------------------------------------------------------------
# 10. Quantify duration and frame differences
# ------------------------------------------------------------

print("\n[6] Numerical property differences")

difference_fields = [
    "avg_fps_difference",
    "nominal_fps_difference",
    "frame_count_difference",
    "video_duration_difference",
    "audio_duration_difference",
    "container_duration_difference"
]

difference_summary = []

for field in difference_fields:

    values = pd.to_numeric(
        success_df[field],
        errors="coerce"
    ).dropna()

    difference_summary.append({
        "property": field,
        "available": int(len(values)),
        "missing": int(len(success_df) - len(values)),
        "mean_signed_difference": (
            float(values.mean()) if len(values) else None
        ),
        "mean_absolute_difference": (
            float(values.abs().mean()) if len(values) else None
        ),
        "median_absolute_difference": (
            float(values.abs().median()) if len(values) else None
        ),
        "max_absolute_difference": (
            float(values.abs().max()) if len(values) else None
        ),
        "min_signed_difference": (
            float(values.min()) if len(values) else None
        ),
        "max_signed_difference": (
            float(values.max()) if len(values) else None
        )
    })

difference_df = pd.DataFrame(difference_summary)

print(difference_df.to_string(index=False))

# ------------------------------------------------------------
# 11. Inspect changed video properties
# ------------------------------------------------------------

print("\n[7] Videos with changed or unknown properties")

changed_mask = pd.Series(
    False,
    index=success_df.index
)

for field in [
    "resolution_preserved",
    "avg_fps_preserved",
    "nominal_fps_preserved",
    "frame_count_preserved"
]:

    changed_mask |= ~success_df[field].eq(True)

changed_df = success_df.loc[changed_mask].copy()

print("Affected videos:", len(changed_df))

if not changed_df.empty:

    display_columns = [
        "split",
        "relative_path",
        "original_avg_fps",
        "encoded_avg_fps",
        "original_nominal_fps",
        "encoded_nominal_fps",
        "original_decoded_frame_count",
        "encoded_decoded_frame_count",
        "resolution_preserved",
        "frame_count_difference",
        "video_duration_difference"
    ]

    print(
        changed_df[display_columns]
        .head(20)
        .to_string(index=False)
    )

    changed_df.to_csv(
        AUDIT_DIR /
        "R16A3B_Pilot_Changed_Properties.csv",
        index=False
    )

# ------------------------------------------------------------
# 12. Save summary tables
# ------------------------------------------------------------

property_summary.to_csv(
    AUDIT_DIR /
    "R16A3B_Pilot_Property_Summary.csv",
    index=False
)

difference_df.to_csv(
    AUDIT_DIR /
    "R16A3B_Pilot_Difference_Summary.csv",
    index=False
)

# ------------------------------------------------------------
# 13. Save reproducibility report
# ------------------------------------------------------------

runtime = time.time() - START

target_success_count = int(
    success_df["target_configuration_ok"].eq(True).sum()
)

summary = {
    "audit_type": "reproduced_historical_transformation",
    "pilot_seed": SEED,
    "pilot_videos": int(len(pilot_df)),
    "successful_audits": int(success_count),
    "failed_audits": int(failure_count),
    "target_configuration_success": target_success_count,
    "changed_or_unknown_video_properties": int(len(changed_df)),
    "fps_tolerance": FPS_TOLERANCE,
    "frame_count_method": "ffprobe_count_frames",
    "ffmpeg_version": ffmpeg_version,
    "ffprobe_version": ffprobe_version,
    "historical_code_sha256": actual_code_hash,
    "encoding_arguments": ENCODING_ARGS,
    "runtime_seconds": runtime,
    "workers": WORKERS,
    "historical_output_files_directly_verified": False,
    "model_training_performed": False,
    "model_inference_performed": False,
    "existing_results_modified": False
}

report_path = (
    AUDIT_DIR /
    "R16A3B_Pilot_Audit_Report.json"
)

with open(report_path, "w") as f:
    json.dump(summary, f, indent=2)

# ------------------------------------------------------------
# 14. Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("R16A-3B SUMMARY")
print("=" * 70)

print("Pilot videos:", len(pilot_df))
print("Successful audits:", success_count)
print("Failed audits:", failure_count)

print(
    "Target encoding configuration verified:",
    f"{target_success_count}/{success_count}"
)

print(
    "Changed or unknown video properties:",
    len(changed_df)
)

print("Temporary re-encoded videos retained: NO")
print("Model training performed: NO")
print("Model inference performed: NO")
print("Existing results modified: NO")

print("Pilot results:", PILOT_CSV)
print("Pilot report:", report_path)

print(f"Runtime: {runtime / 60:.2f} minutes")

assert failure_count == 0, (
    "Inspect pilot failures before full audit."
)

assert target_success_count == success_count, (
    "Unexpected output encoding configuration."
)

print("\nR16A-3B COMPLETED SUCCESSFULLY")
