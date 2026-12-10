# SMD-Net V2 — encoding bias and benchmark reliability on FakeAVCeleb
 
Code for the manuscript:

> **Investigating Encoding Bias and Benchmark Reliability in Audiovisual Deepfake Detection on FakeAVCeleb**
> Ahmad A. Mazhar, Hela Elmannai, Abid Jameel, Aishah Alsehaim, Faisal Hayat, Ali Mohammad Serat, Shaukat Hayat and Iftikhar Ali Khan.
> *Scientific Reports* (under revision, 2026).

SMD-Net V2 is an audiovisual deepfake detector (CNN–Transformer visual encoder, CNN–BiLSTM audio encoder, optional contrastive pretraining and supervised fusion; 28.4 M parameters). The study evaluates it on FakeAVCeleb v1.2 under a frozen, source-identity-disjoint protocol. A training-free codec rule reaches 0.973 balanced accuracy on the test set. After common H.264/AAC re-encoding, balanced accuracy of the frozen models falls by 11–12 percentage points (accuracy by 22–24 points), while ROC-AUC remains 0.975 and 0.965. The findings establish sensitivity to the evaluated encoding transformation on FakeAVCeleb, not a specific causal shortcut.

[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23288367.svg)](https://doi.org/10.5281/zenodo.23288367) [![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23289450.svg)](https://doi.org/10.5281/zenodo.23289450) [![Revision DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25027937.svg)](https://doi.org/10.5281/zenodo.25027937)

**Data, checkpoints and predictions:** [doi.org/10.5281/zenodo.23288367](https://doi.org/10.5281/zenodo.23288367) · **Code (original release):** [doi.org/10.5281/zenodo.23289450](https://doi.org/10.5281/zenodo.23289450)

**Code and revision materials (release v2.0.0):** [doi.org/10.5281/zenodo.25027937](https://doi.org/10.5281/zenodo.25027937). The revision analyses are in the `revision_v2` directory. The DOI [10.5281/zenodo.23289449](https://doi.org/10.5281/zenodo.23289449) always resolves to the latest version of the code.

## Repository structure

```
SMDNet/
├── notebooks/
│   ├── SMDNet_V2_Reproduction.ipynb       clean, linear notebook — start here
│   └── Video_forgery_development.ipynb    complete development notebook with all outputs
├── revision_cells/
│   ├── Cell55_Fast_Revision_Audit.py      identity audit, imbalance-aware metrics
│   ├── Cell56_Full_Test_Codec_Normalization.py   all 3,174 test videos re-encoded (H.264/AAC)
│   └── Cell57_Compute_Cost.py             parameters, FLOPs and inference time
├── revision_v2/                           major-revision analyses and verification (see its README)
│   ├── aggregate_tables/  predictions/  bootstrap/  figures/
│   └── code/              verify_metrics.py, reproduce_revision_analyses.py, historical cells
├── figures/
│   ├── make_figure1.py                    Figure 1 of the original submission
│   ├── make_figures.py                    Figures 2–10 of the original submission
│   └── output/                            figures of the original submission
├── zenodo/
│   └── make_zenodo_archive.py             packages the data artefacts for Zenodo
├── requirements.txt · LICENSE · CITATION.cff · .zenodo.json
└── UPLOAD_GUIDE.md                        step-by-step GitHub and Zenodo instructions
```

"Codec normalisation" in file and cell names refers to the re-encoding described in the manuscript.

## Quick start (Google Colab, T4 GPU)

1. Download the data record from Zenodo ([10.5281/zenodo.23288367](https://doi.org/10.5281/zenodo.23288367)) and place its contents in `MyDrive/SMDNet_V2_ScientificReports` (or point the notebooks at another folder).
2. Download FakeAVCeleb v1.2 from its authors; the notebooks fetch it through KaggleHub (`shreyaty08/fakeavceleb`). Its use is subject to the dataset licence.
3. Open `notebooks/SMDNet_V2_Reproduction.ipynb`:
   - **Part A** re-derives the reported numbers from the frozen artefacts (CPU is enough; minutes).
   - **Part B** runs the re-encoding experiments and compute measurement (T4; about 4–6 h).
   - **Part C** retrains everything from raw data (T4; about 10–14 h).

The development notebook is kept for transparency and is required by the re-encoding experiments, which load the exact model definitions from its code cell 49. Its first 91 cells are the original study; cells 91–102 were added during the first revision (Cells 55–57, figures and export).

## Revision analyses (revision_v2)

The major-revision analyses — score distributions and calibration, threshold re-selection on re-encoded validation data, source-identity-clustered bootstrap, the naturally H.264 subset, the FFprobe media-property audit and the 48-video diagnostic re-verification — are in `revision_v2/`. The bundled statistical analyses can be reproduced on a CPU from the released predictions and result tables, without the original media:

```bash
cd revision_v2
pip install -r requirements-verification.txt
python code/verify_metrics.py
python code/reproduce_revision_analyses.py
```

The second script re-runs the archived R14A, R14B, R14C and R5 analysis cells and confirms that every resulting table and the bootstrap weights are identical to the archived results. Model inference, video re-encoding and the FFprobe media-property audit are not rerun by these scripts: they require the original FakeAVCeleb media, the trained checkpoints and, for inference, a GPU. Those steps are documented by the historical cells in `revision_v2/code/historical_cells/`. Released predictions carry no original file paths or direct person identifiers; test records retain pseudonymized source-cluster labels; see `revision_v2/README.md`.

## Regenerating the original-submission figures

```bash
pip install -r requirements.txt
python figures/make_figure1.py --results path/to/SMDNet_V2_All_Publication_Results --out figures_out
python figures/make_figures.py --results path/to/SMDNet_V2_All_Publication_Results \
       --project path/to/SMDNet_V2_ScientificReports --out figures_out
```

These scripts produce the figures of the original submission. In the revised manuscript, Figs. 1–2 are schematic diagrams, Fig. 10 of the original became Fig. 15, and the new Figs. 10–14 are produced by the revision analyses in `revision_v2/`.

## Frozen protocol

| Item | Value |
|---|---|
| Cohort | 21,476 videos: 21,560 files − 51 label-conflict duplicates − 17 same-label duplicates − 16 without metadata; all decodable |
| Split | Source-identity-disjoint, seed 42: 15,065 / 3,237 / 3,174 videos (350 / 75 / 75 identities); 0 shared source identities or SHA-256 hashes |
| Thresholds (validation only) | Full_SSL 0.75732421875 · NoSSL 0.556396484375 · Visual_Only 0.9638671875 |
| Re-encoded validation thresholds (revision) | Full_SSL 0.375579833984375 · NoSSL 0.1742021560668945 |
| Test inference | Five 0.8-second windows starting at fractions 0, 0.25, 0.5, 0.75 and 1 of the available start-time range; mean probability; CUDA mixed precision |
| Optimiser | AdamW, lr 1e-4, betas (0.9, 0.999), weight decay 1e-4, cosine annealing; seed 42, deterministic cuDNN |
| Re-encoding | libx264 CRF 18, preset medium, yuv420p; AAC 192 kb/s, 16 kHz, mono |

## Where each result comes from

Item numbers follow the revised manuscript. Cell numbers are those printed in the notebooks; development-notebook indices are in parentheses.

| Manuscript item | Source |
|---|---|
| Table 2, training settings | Cells 18, 21, 23D (22, 28, 37) |
| Table 3 and Fig. 3, cohort and split | Cells 4–11 (3–10) |
| Table 5, test performance | Cell 27 (61) |
| Table 6, class-wise precision, recall, F1 | Cell 27 confusion counts; Cell 55 |
| Table 7, accuracy by category | Cell 27 (61) |
| Table 8, paired comparisons | Cell 37 (73); clustered intervals in `revision_v2` (R5) |
| Table 9, encoding attributes | Cell 28 (62) |
| Table 10 and Fig. 9, full-test re-encoding | Cell 56 |
| Table 11 and Fig. 8c–d, 48-video diagnostic | Cells 45, 48–53 (81, 84–89); re-verified in `revision_v2` (R21D) |
| Fig. 8e–f, Visual_Only CRF sweep | Cell 35 (71) |
| Tables 12–13, Figs. 10, 11, 14, calibration and within-codec results | `revision_v2` (R4) |
| Tables 14–15, Figs. 12–13, threshold re-selection and clustered effects | `revision_v2` (R14A–C) |
| Table 16, compute cost | Cell 57 |
| Cross-role identity overlap | Cell 29 (63), Cell 55 |
| Reproducibility checks | Cells 30–32, 51–52 (64–66, 87–88) |
| Supplementary Information | Evidence is distributed across `revision_v2/aggregate_tables/`, `revision_v2/figures/`, the original notebooks and the [original artefact record](https://doi.org/10.5281/zenodo.23288367). The revision folder includes aggregate split and identity-overlap counts, compression results, checkpoint verification records, and revision-stage statistical and media-audit summaries. The original artefact record supplies the frozen splits, checkpoints and original experimental evidence. The stream-copy integrity source table (Table S28) is not bundled; see `revision_v2/code/historical_cells/cell_085.py`. For additional provenance, consult the Supplementary Information and `revision_v2/code/historical_cells/INDEX.md`. |

## Known limitations

- Part C's cell order was reconstructed from the development history and checked by static dependency analysis, not by one uninterrupted run. After a Colab disconnect, run the runtime bootstrap cell (Appendix) and re-run the interrupted cell; training resumes from checkpoints.
- Retraining will not reproduce the checkpoints bit for bit (GPU nondeterminism). Inference with the frozen checkpoints and CUDA AMP reproduces the frozen probabilities to within 2.4 × 10⁻⁸.
- All models were trained once (seed 42). The leading-silence artefact in FakeAVCeleb's fake audio (Smeu et al., arXiv:2412.00175) was not trimmed or experimentally isolated.
- Results are specific to FakeAVCeleb, the evaluated checkpoints and the tested H.264/AAC transformation. The revision analyses were designed after the original test results were known and are exploratory.

## Licence and citation

Code: MIT (see `LICENSE`). Data, predictions and checkpoints on Zenodo: CC BY 4.0. FakeAVCeleb is not redistributed and remains under its authors' licence. Please cite the article above (see `CITATION.cff`).

**Use of AI tools:** Claude (Anthropic) and ChatGPT (OpenAI) assisted with manuscript drafting, revision, analysis code, figure scripts and reproducibility verification. The authors ran all experiments and are responsible for verifying the analyses, code and text.

**Funding:** Princess Nourah bint Abdulrahman University Researchers Supporting Project number (PNURSP2026R972), Princess Nourah bint Abdulrahman University, Riyadh, Saudi Arabia.
