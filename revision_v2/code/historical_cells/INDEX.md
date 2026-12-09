# Historical notebook cells

Files are named by zero-based code-cell index in the development notebook. They are preserved byte-for-byte as run in Google Colab and depend on Google Drive paths, earlier notebook state, the original checkpoints and authorized access to FakeAVCeleb v1.2. They are documentation of what was run, not standalone programs. "Codec normalization" in these cells means the re-encoding described in the manuscript.

| File | Cell | Purpose | Manuscript / SI items |
|---|---|---|---|
| cell_081.py | 45 | 48-video cohort selection and combined H.264/AAC re-encoding | Table 11, Fig. 8c–d |
| cell_082.py | 46 | Paired-media readiness audit | — |
| cell_083.py | 47 | Checkpoint architecture inspection | — |
| cell_084.py | 48 | First paired original/re-encoded inference (FP32) | superseded by Cell 53 |
| cell_085.py | 49 | Video-only and audio-only re-encoding; stream-copy integrity | Table 11, Table S28 |
| cell_086.py | 50 | Container-only (remux) control; FP32 five-condition predictions | Table 11, Tables S29–S30 |
| cell_087.py | 51 | Frozen-prediction reproducibility discrepancy audit | — |
| cell_088.py | 52 | Mixed-precision (AMP) reproducibility of frozen predictions | Methods (reproducibility) |
| cell_089.py | 53 | Final AMP five-condition diagnostic with Holm correction | Table 11, Fig. 8c–d |
| cell_090.py | 54 | Diagnostic cohort selection-bias audit | — |
| cell_094.py | 56 | Full-test-set re-encoding and inference (3,174 videos) | Table 10, Fig. 9 |
| cell_100.py | — | Figure script for the ORIGINAL submission (Figs. 2–10, old numbering). It does not produce the revised figures; its Fig. 2 draws dataset frames and should not be used for publication figures. | none in the revision |
| cell_104–106.py | R1–R3 | Environment and file inventory | — |
| cell_107.py | R4 | Score distributions, calibration, reliability bins, threshold curves, naturally H.264 subset, exact CIs | Tables 12–13, Figs. 10, 11, 14; Tables S8–S13, Fig. S1 |
| cell_108.py | R5 | Source-clustered paired bootstrap | Tables S18–S19, S23, Fig. S2 |
| cell_115.py, 123.py | R12 | Validation media recovery and SHA-256 verification | Methods |
| cell_116–119.py | R13A–B | Restore original inference code; smoke test and Cell 56 compatibility | Methods |
| cell_120.py, 130.py | R13C | Re-encoded validation inference (3,237 videos); initial run and resume | Methods |
| cell_124–126, 128–129.py | R13B-Resume | OpenCV version restoration and compatibility re-check before resume | Methods |
| cell_131.py | R14A | Threshold selection on re-encoded validation data only | Fig. 12, Table S14 |
| cell_132.py | R14B | Independent test evaluation of frozen thresholds | Table 14, Tables S15–S17, Fig. S3 |
| cell_133.py | R14C | Source-clustered bootstrap of threshold policies | Table 15, Fig. 13, Tables S20–S21, S24 |
| cell_136–141.py | R16A | FFprobe media-property audit of 6,411 re-encoded videos | Methods, Tables S6–S7 |
| cell_142–143.py | R21D | Re-verification of the 48-video diagnostic evidence | Tables S27–S30 |

Notebook cells not listed here (for example 109–114, R6–R11 archive and checkpoint recovery) are not included. Their outputs used in the Supplementary Information are provided in `aggregate_tables/` (for example `R11_Verified_Restored_Checkpoints.csv`, Table S25).
