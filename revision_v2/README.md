# SMD-Net V2 — revision materials

Accompanies the revised manuscript *Investigating Encoding Bias and Benchmark Reliability in Audiovisual Deepfake Detection on FakeAVCeleb*. This folder supplements the original repository; it does not replace the original implementation.

- Original code: https://doi.org/10.5281/zenodo.23289450
- Original study artefacts (splits, checkpoints, test predictions, audits): https://doi.org/10.5281/zenodo.23288367
- Revision materials (this folder): [revision Zenodo DOI]

## Contents

| Folder | Contents |
|---|---|
| `aggregate_tables/` | Result tables behind the revision analyses and the Supplementary Information (R4, R5, R11, R14, R16A, R21D, compression tables and dataset-audit tables). |
| `predictions/` | Video-level scores and labels for the 3,174 test videos (original and re-encoded) and the 3,237 re-encoded validation videos. |
| `bootstrap/` | The 2,000 × 75 source-cluster bootstrap weights used in R14C (seed 42). |
| `figures/` | Figures produced by the R4, R5 and R14 analysis cells. |
| `code/` | Verification and reproduction scripts, the Cell 56 re-encoding/inference code, and the historical notebook cells (`code/historical_cells/`, described in `INDEX.md`). |
| `MANIFEST.sha256` | SHA-256 checksums of every file in this folder. |

## Verifying the results

```
python -m pip install -r requirements-verification.txt
python code/verify_metrics.py
python code/reproduce_revision_analyses.py
```

`verify_metrics.py` recomputes the threshold comparison, the validation threshold search, the threshold-sensitivity curves and the reliability bins from the bundled predictions.

`reproduce_revision_analyses.py` re-runs the historical R14A, R14B, R14C and R5 cells unchanged, with the Drive path redirected to a temporary folder, and checks that all ten resulting tables and the bootstrap weights are identical to those in `aggregate_tables/` and `bootstrap/`. This reproduces the validation-selected thresholds, the threshold-policy evaluation and all source-clustered confidence intervals.

Neither script reruns model inference or re-encoding, which require the original media, checkpoints and a GPU. Those steps are documented by the historical cells, and the checkpoints are in the original artefact record.

## Privacy and data

No raw media, file paths or person identities are included. Prediction rows keep their original order but carry no paths. Each test video carries an anonymous source cluster number (`source_cluster`, 0–74) in place of its source identity; cluster numbers follow the sorted order of the original identities, so the seeded bootstrap draws are unchanged. Cluster labels in the bootstrap file are likewise anonymised (`cluster_00`–`cluster_74`); the weights are identical to the archived evidence. Identity-overlap tables give counts only. `R4_Paired_Predictions_With_Metadata.csv` keeps its historical name, but its path and identity metadata have been removed.

FakeAVCeleb v1.2 is available from its original authors under their licence terms and is not redistributed here.

## Scope

All analyses use the frozen checkpoints and original partitions. No model was retrained. Validation-selected thresholds were chosen on re-encoded validation data only; test-label threshold curves are descriptive. The revision analyses were designed after the original test results were known and are exploratory. The historical cells contain the term "codec normalization", which refers to the re-encoding described in the manuscript. The source table for Supplementary Table S28 (stream-copy integrity) is produced by `cell_085.py` and is not bundled.
