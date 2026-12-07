# MIMIC-CXR CSRA Ensemble: multi-label chest X-ray classification with refined labels and box-supervised attention

![ci](https://github.com/TasnimPuc/mimic-cxr-csra-ensemble/actions/workflows/ci.yml/badge.svg)
![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/mimic-cxr-csra-ensemble/main/.github/health/badge.json)

Classifies the **14 CheXpert findings** on MIMIC-CXR chest radiographs at 512 × 512.
The final model is an **ensemble of EfficientNet-B4 and ConvNeXtV2-B** with a class-specific residual attention (CSRA) head.
Most of the work targets five weak classes: Enlarged Cardiomediastinum, Fracture, Lung Lesion, Pleural Other and Consolidation.

**What makes the final ensemble different**
- **Refined labels:**
  - Every MIMIC report is relabelled locally, using CheXbert for most classes and a 4-bit Qwen3-8B for Pleural Other.
  - The labeler for each class is chosen by Cohen κ against 687 radiologist-labelled studies.
  - Where the two best labelers disagree, the label gets half weight in the loss.
- **External radiologist-labelled images:**
  - VinDr-CXR (Vietnam) and NODE21 are mapped to the CheXpert classes and make up 15% of every epoch.
  - VinDr aortic enlargement is mapped to Enlarged Cardiomediastinum.
- **Box-supervised attention:** on the external images, a loss of λ = 0.1 pulls the CSRA class-score maps into the radiologists' boxes.
- **Training and evaluation protocol:**
  - Strong GPU augmentation and capped √(neg/pos) positive weights.
  - Auxiliary severity / age / sex heads.
  - EMA, and cosine cycles with warm restarts.
  - Test-time augmentation (TTA), with per-class thresholds chosen on val + calib only.
  - Equal-logit ensembling.

## Headline results (MIMIC-CXR test unless stated)

| | Final ensemble |
|---|---|
| Image-level mAP (new labels) | 0.4483 |
| Study-level mAP | 0.4717 |
| REFLACX (radiologists reading the image) mAP | 0.604 |
| VinDr-CXR test (unseen hospital) mAP / AUC | 0.596 / 0.928 |

The full report is in **[results/REPORT.md](results/REPORT.md)**: per-class metrics, gold sets, leakage check, ablation and label ceiling.
It contains aggregate numbers only.

## Repository layout
```
src/                 code (single source of truth, written into the notebook by %%writefile cells)
  ft_core.py         split, 512 cache, dataset + GPU augmentation, CSRA Net, losses (incl. box loss), DDP training,
                     inference, TTA / thresholds, reports, gold evaluation (radiologist test, REFLACX, PE-severity), Grad-CAM
  ft_train.py        torchrun entry points
  ft_infer.py
  ext_core.py        VinDr-CXR + NODE21 -> 512 cache, label mapping, boxes
  rl_core.py         relabelling: labeler gate (Cohen κ), CheXbert, local LLM workers, assembly
  rl_llm_worker.py
  abl4_core.py       ablation round 4 (proxy runs, job queue in the bucket)
  abl4_worker.py
  export_core.py     results from the bucket -> results_*.zip (GitHub-safe) + private_*.zip (your backup)
notebooks/kaggle_run.ipynb       the whole pipeline in ONE Kaggle notebook (generated, outputs stripped):
                                 CONFIG (RUN / ACCOUNT / MODEL) -> setup -> project code -> auth ->
                                 0 split -> 1 relabel -> 2 external -> 3 ablation -> 4 train -> 5 ensemble -> 6 export
notebooks/runs/                  the real executed Kaggle runs with outputs (X-ray images and identifiers removed)
tools/build_notebooks.py         regenerate the notebook after editing src/ or tools/cells/
tools/sanitize_runs.py           clean a downloaded executed notebook before it goes into notebooks/runs/
tools/cells/                     the notebook's own cells: _common/ (config, setup, auth) + one folder per stage
tests/                           CPU tests on synthetic data (CI)
results/                         REPORT.md + figures + aggregate tables (from RUN = ["export"])
```

## Run on Kaggle
Import **`notebooks/kaggle_run.ipynb`** and use the same notebook for every stage.

Settings every run needs:
- Internet **On**, notebook **Private**.
- Add-ons → **Google Cloud SDK** attached.
- `GCS_PROJECT` / `BUCKET` set in the CONFIG cell.
- PhysioNet credentials only as Kaggle secrets `PHYSIONET_USER` / `PHYSIONET_PASS`.

Choose the stages for the session with `RUN` in the CONFIG cell, then **Save & Run All**.
Cells of the other stages are skipped (`%%stage` cell magic), and every stage resumes from the bucket after a session ends.

| Order | `RUN` | Accelerator | Accounts / sessions |
|---|---|---|---|
| 0 | `"split"` | CPU | once |
| 1 | `"relabel"` | GPU T4 × 2 | `ACCOUNT="A"` (+ `"B"` for extra LLM workers) |
| 2 | `"external"` | CPU | `ACCOUNT="A"` and `"B"` in parallel |
| 3 | `"ablation"` | GPU T4 × 2 | optional, reproduces the design decision; 2-3 accounts |
| 4 | `"train"` | GPU T4 × 2 | `MODEL="effb4"` and `MODEL="convnextv2"` on two accounts in parallel |
| 5 | `"ensemble"` | CPU | after both members |
| 6 | `"export"` | CPU | any time the bucket can be read |

CPU stages can share one session, e.g. `RUN = ["ensemble", "export"]`.

Every stage ends with a **results zip in the Output tab**:
- `results_<stage>.zip` is GitHub-safe;
- `private_<stage>.zip` is your own backup.

Result files are also mirrored locally during the run, so the zip is complete even if the bucket can no longer be written.

**Without the bucket (your own downloaded files):**
1. Upload your checkpoint / result folders as a **private** Kaggle dataset. Any folder layout works:
   - files are recognised by name (`ens_inputs_*.npz`, `ensemble_ft2_*`, `split.parquet`, ...);
   - per-model files (`DONE.json`, `history.csv`, `results/*.csv`) are recognised by a folder name containing `eff` or `conv`.
2. Attach the dataset (Add Input) and set `LOCAL_STORE = "auto"` and `STOP_ON_ERROR = False`.
   Set `RUN = ["ensemble", "export"]`, or `["export"]` if you have no `ens_inputs_*.npz`.
3. Save & Run All. The storage cell lists which file went where, plus a checklist of what is missing.
   A stage whose required inputs are missing is skipped.

**Executed runs:** the original Kaggle sessions, with their outputs, are in [`notebooks/runs/`](notebooks/runs/).
Before publishing, X-ray images and identifiers were removed with `tools/sanitize_runs.py`.

**Get the results into this repo:** run with `RUN = ["export"]`, download `results_for_github.zip` and unzip it in the repository root.
Keep `private_backup.zip` (predictions, label tables, weights) on your own disk only.

## Local / CI
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install timm numpy pandas scikit-learn matplotlib pyarrow nbformat ipython pytest
python -m pytest -q                    # CSRA head, Net, box loss, thresholds, export privacy rules, notebook sync, stage switch
python tools/build_notebooks.py        # regenerate the notebook after editing src/ or tools/cells/
```

## Data use and privacy
**Code only.** No images, reports, labels, predictions or weights are in this repository.

| Data | Access |
|---|---|
| MIMIC-CXR-JPG 2.1.0, MIMIC-CXR reports, REFLACX, PE-severity | PhysioNet credentialed access (your own DUA) |
| VinDr-CXR | PhysioNet credentialed access |
| NODE21 | CC BY-NC-ND (research only) |

- Reports are processed **only inside the private Kaggle session**. CheXbert and the LLM run locally; nothing is sent to an online API.
- Weights trained on these data are **not** published here. PhysioNet asks for derived models to be shared under the same agreement.
  `.gitignore` blocks `*.pt`, `*.npz`, `*.parquet` and images.
- The public results zip contains aggregate metrics only (counts between 1 and 9 are shown as `<10`).
  Demo cells that display X-rays exist only in your private notebook output.

## License
MIT (code). The datasets keep their own licences and data use agreements.
