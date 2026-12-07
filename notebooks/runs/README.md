# Executed runs

The real Kaggle sessions that produced the final ensemble, with their outputs (logs, tables, training curves, ROC and
confusion plots). They were run before the code was merged into `kaggle_run.ipynb`, so the cells differ in layout,
but the code is the same as in `src/`.

| Notebook | `kaggle_run.ipynb` stage |
|---|---|
| `run_1_relabel.ipynb` | `relabel` |
| `run_2_external.ipynb` | `external` |
| `run_3_ablation_r4.ipynb` | `ablation` |
| `run_4_train_effb4.ipynb`, `run_4_train_convnextv2.ipynb` | `train` (`MODEL="effb4"` / `"convnextv2"`) |
| `run_5_ensemble_gold.ipynb` | `ensemble` |

Cleaned with `tools/sanitize_runs.py` before publishing:
- radiograph images were removed (prediction demos, Grad-CAM examples, dataset previews);
- lines with report text or patient / study / image identifiers were replaced by `[line redacted]`.

The tests check that this stays true.
