# ============================================================
# REVISION CELL R1: Environment and Existing Files Verification
# ============================================================

import os
import torch
import shutil
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive")

print("=" * 70)
print("SMD-Net V2 — Major Revision")
print("=" * 70)

# 1. Environment verification
print("\n[1] Environment")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Google Drive mounted:", DRIVE_ROOT.exists())
print("FFmpeg:", shutil.which("ffmpeg"))
print("FFprobe:", shutil.which("ffprobe"))

disk = shutil.disk_usage("/content")
print(f"Available local storage: {disk.free / 1024**3:.2f} GB")

# 2. Search for existing research files
print("\n[2] Searching existing SMD-Net files...")

keywords = [
    "smdnet", "smd_net", "smd-net",
    "fakeavceleb", "cell56", "full_ssl",
    "nossl", "visual_only", "video_forgery"
]

extensions = {
    ".pt", ".pth", ".ckpt", ".csv", ".json",
    ".zip", ".ipynb", ".parquet", ".npz", ".pkl"
}

matched_files = []
matched_dirs = []

for root, dirs, files in os.walk(DRIVE_ROOT):

    for directory in dirs:
        if any(k in directory.lower() for k in keywords):
            matched_dirs.append(str(Path(root) / directory))

    # Avoid traversing large video and extracted-frame folders
    dirs[:] = [
        d for d in dirs
        if d.lower() not in {
            "frames", "videos", "images", "__pycache__",
            ".git", "node_modules", "fakeavceleb_v1.2"
        }
    ]

    relevant_path = any(k in root.lower() for k in keywords)

    for filename in files:
        path = Path(root) / filename

        if path.suffix.lower() not in extensions:
            continue

        if relevant_path or any(
            k in filename.lower() for k in keywords
        ):
            matched_files.append(str(path))

# 3. Report directories
print("\n[3] Relevant directories")

for path in sorted(set(matched_dirs)):
    print(path)

# 4. Report checkpoints
print("\n[4] Model checkpoints")

checkpoints = [
    p for p in matched_files
    if Path(p).suffix.lower() in {".pt", ".pth", ".ckpt"}
]

for path in sorted(set(checkpoints)):
    print(path)

# 5. Report experimental results
print("\n[5] Saved predictions, metadata and archives")

results = [
    p for p in matched_files
    if Path(p).suffix.lower() not in {".pt", ".pth", ".ckpt"}
]

for path in sorted(set(results)):
    print(path)

# 6. Summary
print("\n" + "=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)

print("Relevant directories:", len(set(matched_dirs)))
print("Model checkpoints:", len(set(checkpoints)))
print("Result files:", len(set(results)))

print("\nRevision Cell R1 completed.")
print("No existing files were modified.")