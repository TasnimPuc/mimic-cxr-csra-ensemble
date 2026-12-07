---
## 6 · Export results from the bucket → downloadable zips
`RUN = ["export"]` · CPU · any time the bucket can be read

Run this when the bucket can still be **read**, even if it can no longer be written or downloaded from the console.

| File (Output tab) | Content | Where it goes |
|---|---|---|
| `results_for_github.zip` | `results/REPORT.md`, figures (ROC, per-class AP, training curves) and every aggregate result table (counts 1-9 shown as `<10`) | unzip into the repository root |
| `private_backup.zip` | predictions (`*.npz`), label tables (`*.parquet`), and with `INCLUDE_WEIGHTS` the member weights | your own disk only - **never** commit, upload or share |

Keep this notebook **Private**: its Output tab holds the private zip.
