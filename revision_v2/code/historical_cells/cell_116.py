# ============================================================
# R13A — Prepare Original Inference Protocol
# ============================================================

import subprocess
import hashlib
from pathlib import Path

REPO = Path("/content/SMDNet_GitHub_Recovery")

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
CODE = REVISION / "Code"

CODE.mkdir(parents=True, exist_ok=True)

SCRIPT = "revision_cells/Cell56_Full_Test_Codec_Normalization.py"

result = subprocess.run(
    ["git", "show", f"HEAD:{SCRIPT}"],
    cwd=REPO,
    capture_output=True,
    check=True
)

source = result.stdout.decode("utf-8")

destination = CODE / "Original_Cell56.py"
destination.write_text(source)

print("=" * 70)
print("R13A — Original Inference Protocol")
print("=" * 70)

print("Source:", SCRIPT)
print("SHA-256:", hashlib.sha256(result.stdout).hexdigest())
print("Saved:", destination)

print("\nORIGINAL SOURCE CODE\n")

for number, line in enumerate(source.splitlines(), 1):
    print(f"{number:04d}: {line}")

print("\n" + "=" * 70)
print("R13A COMPLETED")
print("No training or inference performed.")
print("Original results preserved.")