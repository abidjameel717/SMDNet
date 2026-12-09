# ============================================================
# R13B-Resume — Restore Original Models and Runtime
# ============================================================

import json
import hashlib
import subprocess
import torch
import cv2
import torchaudio
from pathlib import Path

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"
LOGS = REVISION / "Logs"
CODE = REVISION / "Code"

signature = json.loads(
    (LOGS / "R13C_Run_Signature.json").read_text()
)

recovery = json.loads(
    (LOGS / "R12_Resume_Report.json").read_text()
)

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            h.update(chunk)

    return h.hexdigest()

print("=" * 70)
print("R13B-Resume — Original Model Restoration")
print("=" * 70)

assert torch.cuda.is_available()

# ------------------------------------------------------------
# 1. Verify runtime compatibility
# ------------------------------------------------------------

current = {
    "torch_version": str(torch.__version__),
    "cuda_version": str(torch.version.cuda),
    "gpu": torch.cuda.get_device_name(0),
    "opencv_version": cv2.__version__,
    "torchaudio_version": torchaudio.__version__,
    "ffmpeg_version": subprocess.check_output(
        ["ffmpeg", "-version"], text=True
    ).splitlines()[0]
}

print("\nRuntime compatibility:")

for key, value in current.items():

    matched = value == signature[key]

    print(
        key, ":", value,
        "|", "MATCHED" if matched else "DIFFERENT"
    )

assert all(
    value == signature[key]
    for key, value in current.items()
), "Runtime signature mismatch. Inspect before continuing."

# ------------------------------------------------------------
# 2. Verify original source and notebook
# ------------------------------------------------------------

source = CODE / "Original_Cell56.py"
notebook = PROJECT / "Video_forgery (1).ipynb"

assert sha256_file(source) == signature["source_sha256"]

assert sha256_file(notebook) == signature["notebook_sha256"]

print("\nOriginal Cell56 source: VERIFIED")
print("Original notebook: VERIFIED")

# ------------------------------------------------------------
# 3. Verify original checkpoints
# ------------------------------------------------------------

checkpoints = {
    "Full_SSL":
        PROJECT /
        "04_Checkpoints/Full_SSL_Initialized_Fast/"
        "smdnet_v2_full_best.pt",

    "NoSSL":
        PROJECT /
        "04_Checkpoints/NoSSL_Fast/"
        "smdnet_v2_nossl_best.pt"
}

for model, path in checkpoints.items():

    assert path.is_file()

    assert sha256_file(path) == (
        signature["checkpoint_hashes"][model]
    )

    print(model, "checkpoint: VERIFIED")

# ------------------------------------------------------------
# 4. Restore original Cell56 inference namespace
# ------------------------------------------------------------

lines = source.read_text().splitlines()

NS = {"__name__": "__main__"}

def execute_original(start, end):

    code = "\n".join(lines[start-1:end])

    exec(
        compile(
            code,
            f"Original_Cell56_lines_{start}_{end}",
            "exec"
        ),
        NS
    )

# Original imports and configuration
execute_original(21, 34)
execute_original(36, 37)
execute_original(40, 42)
execute_original(51, 53)
execute_original(55, 63)
execute_original(65, 78)

# Original model definitions and checkpoint loading
execute_original(103, 143)

# Restore dataset location
NS["DATA_ROOT"] = Path(recovery["dataset_root"])

assert NS["DATA_ROOT"].is_dir()

NS["LOCAL_NORM"] = Path(
    "/content/R13_validation_normalized"
)

NS["LOCAL_NORM"].mkdir(
    parents=True,
    exist_ok=True
)

# Original normalization and inference functions
execute_original(171, 216)

# ------------------------------------------------------------
# 5. Verify restored models and functions
# ------------------------------------------------------------

assert set(NS["models"]) == {"Full_SSL", "NoSSL"}

assert callable(NS["normalize"])
assert callable(NS["infer"])

assert sha256_file(NS["NOTEBOOK"]) == (
    signature["notebook_sha256"]
)

for name, model in NS["models"].items():

    model.eval()

    print(
        name,
        "| Device:", next(model.parameters()).device,
        "| Evaluation mode:", not model.training
    )

print("\nDataset root:", NS["DATA_ROOT"])

report = {
    "runtime_compatible": True,
    "source_verified": True,
    "notebook_verified": True,
    "checkpoints_verified": True,
    "models_restored": list(NS["models"]),
    "runtime": current,
    "dataset_root": str(NS["DATA_ROOT"]),
    "training_performed": False
}

(LOGS / "R13B_Resume_Report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("R13B-RESUME COMPLETED SUCCESSFULLY")
print("=" * 70)

print("Original models restored.")
print("No model retraining performed.")
print("Saved validation predictions preserved.")