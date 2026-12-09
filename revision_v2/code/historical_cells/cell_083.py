# =============================================================================
# CELL 47 — CHECKPOINT ARCHITECTURE AND INFERENCE CONFIGURATION AUDIT
# SMD-Net V2 | Scientific Reports
#
# CPU ONLY | NO TRAINING | NO DATASET DOWNLOAD
# =============================================================================

import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import torch
from google.colab import drive

drive.mount("/content/drive")

ROOT = Path("/content/drive/MyDrive/SMDNet_V2_ScientificReports")

OUT = ROOT / "10_Codec_Normalization_Experiment/Logs"
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "Full_SSL": (
        ROOT /
        "04_Checkpoints/Full_SSL_Initialized_Fast/"
        "smdnet_v2_full_best.pt"
    ),
    "NoSSL": (
        ROOT /
        "04_Checkpoints/NoSSL_Fast/"
        "smdnet_v2_nossl_best.pt"
    ),
    "VisualOnly": (
        ROOT /
        "04_Checkpoints/VisualOnly_Fast/"
        "smdnet_v2_visual_only_best.pt"
    ),
    "StageA_SSL": (
        ROOT /
        "04_Checkpoints/StageA_SSL/"
        "smdnet_v2_stageA_ssl_best.pt"
    )
}

def describe(value):

    if isinstance(value, torch.Tensor):
        return {
            "type": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype)
        }

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if isinstance(value, dict):
        return {
            str(k): describe(v)
            for k, v in list(value.items())[:50]
        }

    if isinstance(value, (list, tuple)):
        return [
            describe(v)
            for v in list(value)[:30]
        ]

    return {
        "type": type(value).__name__,
        "representation": str(type(value))
    }

def find_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        return None, None

    for key in [
        "model_state_dict",
        "state_dict",
        "model",
        "net",
        "weights"
    ]:

        candidate = checkpoint.get(key)

        if isinstance(candidate, dict):

            tensor_values = [
                v for v in candidate.values()
                if isinstance(v, torch.Tensor)
            ]

            if tensor_values:
                return candidate, key

    tensor_values = [
        v for v in checkpoint.values()
        if isinstance(v, torch.Tensor)
    ]

    if tensor_values:
        return checkpoint, "root"

    return None, None

reports = {}
layer_records = []

print("=" * 90)
print("CELL 47 — SMD-NET V2 CHECKPOINT INSPECTION")
print("=" * 90)

for model_name, path in CHECKPOINTS.items():

    print(f"\nMODEL: {model_name}")
    print("Path:", path)

    if not path.is_file():
        print("MISSING")
        reports[model_name] = {
            "status": "missing"
        }
        continue

    try:

        # weights_only=True avoids unrestricted pickle object loading.
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        state, state_key = find_state_dict(checkpoint)

        if state is None:
            raise RuntimeError(
                "No tensor state dictionary found."
            )

        top_level = {}

        if isinstance(checkpoint, dict):

            for key, value in checkpoint.items():

                if key == state_key:
                    continue

                if key in [
                    "optimizer_state_dict",
                    "scheduler_state_dict",
                    "scaler_state_dict"
                ]:
                    top_level[key] = {
                        "type": "training_state_omitted"
                    }
                    continue

                top_level[key] = describe(value)

        layers = []

        for key, value in state.items():

            if not isinstance(value, torch.Tensor):
                continue

            record = {
                "model": model_name,
                "layer": key,
                "shape": str(tuple(value.shape)),
                "dtype": str(value.dtype),
                "parameters": int(value.numel())
            }

            layers.append(record)
            layer_records.append(record)

        parameter_count = sum(
            r["parameters"]
            for r in layers
        )

        reports[model_name] = {
            "status": "inspected",
            "checkpoint_path": str(path),
            "checkpoint_size_mb": round(
                path.stat().st_size / 1048576, 3
            ),
            "state_dictionary_key": state_key,
            "tensor_count": len(layers),
            "tensor_elements": parameter_count,
            "top_level_metadata": top_level,
            "first_40_layers": layers[:40],
            "last_20_layers": layers[-20:]
        }

        print("State key:", state_key)
        print("Tensor entries:", len(layers))
        print("Tensor elements:", f"{parameter_count:,}")

        print("\nFirst 15 tensor names:")
        for item in layers[:15]:
            print(
                " ",
                item["layer"],
                item["shape"]
            )

        print("\nLast 10 tensor names:")
        for item in layers[-10:]:
            print(
                " ",
                item["layer"],
                item["shape"]
            )

        print("\nCheckpoint metadata keys:")
        print(list(top_level.keys()))

    except Exception as error:

        reports[model_name] = {
            "status": "inspection_failed",
            "error": str(error)
        }

        print("Inspection failed:", error)

# ---------------------------------------------------------------------------
# SAVE ARCHITECTURE AUDIT
# ---------------------------------------------------------------------------

JSON_PATH = OUT / "Cell47_Checkpoint_Architecture_Audit.json"
CSV_PATH = OUT / "Cell47_Checkpoint_Tensor_Inventory.csv"

with open(JSON_PATH, "w") as f:
    json.dump(
        {
            "project": "SMD-Net V2",
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "torch_version": torch.__version__,
            "models": reports,
            "inference_performed": False,
            "training_performed": False
        },
        f,
        indent=2
    )

pd.DataFrame(
    layer_records
).to_csv(
    CSV_PATH,
    index=False
)

print("\n" + "=" * 90)
print("CELL 47 — COMPLETE")
print("=" * 90)

print("Architecture audit:", JSON_PATH)
print("Tensor inventory:", CSV_PATH)

print("\nCheckpoint inspection completed.")
print("No inference or training was performed.")
print("=" * 90)