#!/usr/bin/env python3
"""Re-run the archived revision analyses R14A, R14B, R14C and R5 on the bundled
prediction files and compare every output table with aggregate_tables/.

The historical notebook cells in code/historical_cells/ are executed unchanged,
except that the Google Drive project path is redirected to a temporary folder.
Video paths and source identities are not released, so the script builds that
folder from the bundled files: videos receive neutral row identifiers and each
test video carries its anonymous source cluster (cluster_00 ... cluster_74).
The anonymous clusters preserve the sorted order of the original identities,
so the seeded source-clustered bootstrap draws are identical.

Usage (from the revision folder):  python code/reproduce_revision_analyses.py
Requires: numpy, pandas, scikit-learn, matplotlib.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "code" / "historical_cells"
DRIVE = "/content/drive/MyDrive/SMDNet_V2_ScientificReports"
STEPS = [("R14A", "cell_131.py"), ("R14B", "cell_132.py"),
         ("R14C", "cell_133.py"), ("R5", "cell_108.py")]
COMPARE = ["R14A_Validation_Threshold_Comparison", "R14A_Validation_Threshold_Search",
           "R14B_Test_Threshold_Comparison", "R14B_Threshold_Recovery_Analysis",
           "R14C_Clustered_Metric_CI", "R14C_Paired_Threshold_Effects",
           "R14C_Paired_Model_Comparisons", "R5A_Clustered_Metric_Confidence_Intervals",
           "R5B_Clustered_Paired_Encoding_Effects", "R5C_Clustered_Paired_Model_Comparisons"]


def build_project(project: Path):
    rev = project / "13_Major_Revision"
    for d in ["Predictions", "Tables", "Figures", "Logs"]:
        (rev / d).mkdir(parents=True, exist_ok=True)
    (project / "12_Full_Test_Codec_Normalization" / "Tables").mkdir(parents=True)
    (project / "02_Splits").mkdir()

    read = lambda p: pd.read_csv(p, float_precision="round_trip")
    val = read(ROOT / "predictions" / "R13C_Validation_Normalized_Predictions.csv")
    val.insert(0, "rel", [f"validation_{i:05d}" for i in range(len(val))])
    val.to_csv(rev / "Predictions" / "R13C_Validation_Normalized_Predictions.csv", index=False)
    (rev / "Logs" / "R13C_Validation_Inference_Report.json").write_text(json.dumps({
        "complete": True, "successful_videos": len(val), "failed_videos": 0,
        "training_performed": False, "threshold_selection_performed": False,
        "test_predictions_modified": False}))

    test = read(ROOT / "predictions" / "R4_Paired_Predictions_With_Metadata.csv")
    test.insert(0, "rel", [f"test_{i:05d}" for i in range(len(test))])
    cluster = test["source_cluster"].map(lambda i: f"cluster_{int(i):02d}")
    scores = ["rel", "label", "Full_SSL_original", "NoSSL_original",
              "Full_SSL_normalized", "NoSSL_normalized"]
    test[scores].to_csv(project / "12_Full_Test_Codec_Normalization" / "Tables" /
                        "Cell56_paired_video_predictions.csv", index=False)
    r4 = test[scores].assign(source_key_inventory=cluster,
                             video_codec=test["video_codec"], category=test["category"])
    r4.to_csv(rev / "Predictions" / "R4_Paired_Predictions_With_Metadata.csv", index=False)
    pd.DataFrame({"relative_path": test["rel"], "split": "test",
                  "source_key_metadata": cluster, "binary_label": test["label"]}).to_csv(
        project / "02_Splits" / "fakeavceleb_source_disjoint_split_seed42_media_audited.csv",
        index=False)


def tables_equal(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, "shape or columns differ"
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            if not np.allclose(x, y, rtol=0, atol=1e-10, equal_nan=True):
                return False, f"{c}: max abs difference {np.nanmax(np.abs(x - y)):.3g}"
        elif not (a[c].astype(str) == b[c].astype(str)).all():
            return False, f"{c}: text differs"
    return True, "identical"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        build_project(project)
        env = dict(os.environ, MPLBACKEND="Agg")
        for name, cell in STEPS:
            src = (CELLS / cell).read_text(encoding="utf-8").replace(DRIVE, str(project))
            script = Path(tmp) / f"{name}.py"
            script.write_text(src, encoding="utf-8")
            run = subprocess.run([sys.executable, str(script)], cwd=tmp, env=env,
                                 capture_output=True, text=True)
            if run.returncode:
                print(run.stdout[-2000:], run.stderr[-2000:])
                raise SystemExit(f"{name} failed")
            print(f"{name}: completed")

        out = project / "13_Major_Revision" / "Tables"
        failures = 0
        for t in COMPARE:
            ok, msg = tables_equal(pd.read_csv(out / f"{t}.csv"),
                                   pd.read_csv(ROOT / "aggregate_tables" / f"{t}.csv"))
            failures += not ok
            print(f"{t}: {'PASS' if ok else 'MISMATCH'} ({msg})")
        w_new = np.load(out / "R14C_Bootstrap_Weights.npz")["weights"]
        w_ref = np.load(ROOT / "bootstrap" / "R14C_Bootstrap_Weights.npz")["weights"]
        ok = np.array_equal(w_new, w_ref)
        failures += not ok
        print(f"R14C bootstrap weights: {'PASS' if ok else 'MISMATCH'}")
        thr = json.loads((project / "13_Major_Revision" / "Logs" /
                          "R14A_Frozen_Normalized_Thresholds.json").read_text())
        print("Validation-selected thresholds:", thr["normalized_validation_thresholds"])
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
