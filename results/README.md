# results/

Filled by `notebooks/kaggle_run.ipynb` with `RUN = ["export"]`: download `results_for_github.zip` from the notebook's Output tab and
unzip it in the repository root. It creates:

- `results/REPORT.md` - summary report (final ensemble per-class test metrics, training, ablation, relabelling, every table)
- `results/figures/` - ROC, per-class AP, training curves
- `results/tables/` - every aggregate result table, with the same paths as in the bucket

Aggregate numbers only. Counts between 1 and 9 are shown as `<10`. No images, predictions or patient-level data.
