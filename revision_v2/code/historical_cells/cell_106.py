# ============================================================
# REVISION CELL R3: Prediction and Metadata Schema Verification
# ============================================================

from pathlib import Path
import pandas as pd
import json
import zipfile

PROJECT = Path(
    "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
)

REVISION = PROJECT / "13_Major_Revision"

for folder in ["Tables", "Figures", "Logs", "Predictions"]:
    (REVISION / folder).mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("SMD-Net V2 — Revision Data Verification")
print("=" * 70)

# ------------------------------------------------------------
# 1. Identify important existing files
# ------------------------------------------------------------

files = {
    "Full_SSL_Test":
        PROJECT / "05_Predictions/"
        "smdnet_v2_final_test_5window_predictions.csv",

    "NoSSL_Test":
        PROJECT / "05_Predictions/"
        "smdnet_v2_nossl_test_5window_predictions.csv",

    "Visual_Only_Test":
        PROJECT / "05_Predictions/"
        "smdnet_v2_visual_only_test_5window_predictions.csv",

    "Full_SSL_Validation":
        PROJECT / "05_Predictions/"
        "smdnet_v2_full_validation_predictions.csv",

    "NoSSL_Validation":
        PROJECT / "05_Predictions/"
        "smdnet_v2_nossl_validation_predictions.csv",

    "Dataset_Split":
        PROJECT / "02_Splits/"
        "fakeavceleb_source_disjoint_split_seed42_media_audited.csv",

    "Media_Metadata":
        PROJECT / "01_Metadata/"
        "fakeavceleb_media_integrity_audit.csv"
}

DATA = {}

for name, path in files.items():

    print("\n" + "-" * 70)
    print(name)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path, low_memory=False)
    DATA[name] = df

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nFirst two records:")
    print(df.head(2).to_string(index=False))

# ------------------------------------------------------------
# 2. Inspect full-test normalization experiment
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FULL-TEST CODEC NORMALIZATION FILES")
print("=" * 70)

codec_dir = PROJECT / "12_Full_Test_Codec_Normalization"

if codec_dir.exists():

    for path in sorted(codec_dir.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".csv", ".json", ".zip", ".xlsx"
        }:
            continue

        print(
            path.relative_to(PROJECT),
            f"| {path.stat().st_size / 1024**2:.3f} MB"
        )

        if path.suffix.lower() == ".csv":

            try:
                df = pd.read_csv(path, low_memory=False)

                print("  Shape:", df.shape)
                print("  Columns:", df.columns.tolist())

                if len(df) >= 3000:
                    print("  First record:")
                    print(df.head(1).to_string(index=False))

            except Exception as e:
                print("  Read error:", str(e))

else:
    print("Normalization directory not found.")

# ------------------------------------------------------------
# 3. Inspect archived ZIP contents for checkpoints
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("ARCHIVE AND CHECKPOINT INSPECTION")
print("=" * 70)

archives = list(PROJECT.rglob("*.zip"))

for archive in archives:

    print("\nArchive:", archive.relative_to(PROJECT))

    try:
        with zipfile.ZipFile(archive) as z:

            names = z.namelist()

            checkpoints = [
                n for n in names
                if n.lower().endswith(
                    (".pt", ".pth", ".ckpt", ".safetensors")
                )
            ]

            predictions = [
                n for n in names
                if n.lower().endswith(".csv")
                and any(
                    k in n.lower()
                    for k in ["prediction", "cell56", "paired"]
                )
            ]

            print("Total archive entries:", len(names))
            print("Checkpoint files:", checkpoints)

            print("Relevant prediction files:")

            for n in predictions[:30]:
                print(" ", n)

    except Exception as e:
        print("Archive inspection error:", str(e))

# ------------------------------------------------------------
# 4. Inspect dataset and checkpoint directories
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATASET AND CHECKPOINT DIRECTORIES")
print("=" * 70)

for name in ["00_Datasets", "03_Preprocessed", "04_Checkpoints"]:

    folder = PROJECT / name

    print("\nDirectory:", name)

    if folder.exists():

        items = list(folder.iterdir())

        print("Top-level entries:", len(items))

        for item in items[:20]:
            print(" ", item.name)

    else:
        print("Directory missing.")

# ------------------------------------------------------------
# 5. Save verification summary
# ------------------------------------------------------------

summary = {
    "project": str(PROJECT),
    "revision_directory": str(REVISION),
    "loaded_files": {
        name: {
            "rows": len(df),
            "columns": df.columns.tolist()
        }
        for name, df in DATA.items()
    },
    "archives": [str(p) for p in archives]
}

with open(
    REVISION / "Logs/R3_data_verification.json", "w"
) as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("REVISION CELL R3 COMPLETED")
print("=" * 70)

print("Successfully loaded datasets:", len(DATA))
print("Revision output directory:", REVISION)
print("Original experimental files preserved.")