# ============================================================
# REVISION CELL R2: Inspect Existing Project Directories
# ============================================================

from pathlib import Path
from collections import Counter
import os

ROOT = Path("/content/drive/MyDrive")

PROJECT_DIRS = [
    ROOT / "SMDNet_V2_ScientificReports",
    ROOT / "SMDNet_V2_ScientificReports (1)"
]

print("=" * 70)
print("SMD-Net V2 — Detailed Project Inspection")
print("=" * 70)

for project in PROJECT_DIRS:

    print(f"\nPROJECT: {project}")

    if not project.exists():
        print("Directory not found.")
        continue

    print("\n[1] Top-level contents")

    for item in sorted(project.iterdir()):
        kind = "DIR" if item.is_dir() else "FILE"
        print(f"  [{kind}] {item.name}")

    print("\n[2] Detailed file inventory")

    counts = Counter()
    relevant = []

    for root, dirs, files in os.walk(project):

        for filename in files:

            path = Path(root) / filename
            suffix = path.suffix.lower()

            counts[suffix or "no_extension"] += 1

            if suffix in {
                ".pt", ".pth", ".ckpt", ".safetensors",
                ".csv", ".json", ".zip", ".ipynb",
                ".npy", ".npz", ".pkl", ".parquet",
                ".xlsx", ".gz", ".tar", ".yaml", ".txt"
            }:
                relevant.append(path)

    print("\nFile types:")

    for suffix, count in counts.most_common():
        print(f"  {suffix}: {count}")

    print("\nResearch files:")

    for path in sorted(relevant)[:150]:
        size_mb = path.stat().st_size / 1024**2
        print(f"  {path.relative_to(project)} | {size_mb:.3f} MB")

    print("\nTotal files:", sum(counts.values()))
    print("Research files:", len(relevant))

print("\n" + "=" * 70)
print("Local runtime contents")
print("=" * 70)

for item in sorted(Path("/content").iterdir()):
    print(item)

print("\nRevision Cell R2 completed.")
print("No files modified.")