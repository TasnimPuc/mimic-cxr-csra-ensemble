# MIMIC-CXR CSRA ensemble - Kaggle run (EfficientNet-B4 + ConvNeXtV2-B @512)

One notebook for the whole pipeline. **Choose the stages for this session in the CONFIG cell (`RUN`), then Save & Run All.**
Cells of stages that are not in `RUN` are skipped automatically (they print `[skipped]`).

**Before Run All**
1. Settings → Internet **On**, notebook **Private**, accelerator as in the table below.
2. Add-ons → **Google Cloud SDK** (your private bucket). Secrets `PHYSIONET_USER` / `PHYSIONET_PASS` for `split` and `external`.
3. Set `GCS_PROJECT` / `BUCKET` once, and `RUN`, `ACCOUNT`, `MODEL` per session.

| Order | `RUN` | Accelerator | Accounts / sessions |
|---|---|---|---|
| 0 | `"split"` | None (CPU) | once |
| 1 | `"relabel"` | GPU T4 × 2 | `ACCOUNT="A"` (+ `"B"` for extra LLM workers) |
| 2 | `"external"` | None (CPU) | `ACCOUNT="A"` and `"B"` in parallel |
| 3 | `"ablation"` | GPU T4 × 2 | optional; 2-3 accounts, a different `ACCOUNT` each |
| 4 | `"train"` | GPU T4 × 2 | `MODEL="effb4"` and `MODEL="convnextv2"` (two accounts in parallel) |
| 5 | `"ensemble"` | None (CPU) | after both members |
| 6 | `"export"` | None (CPU) | any time the bucket can be read |

Every stage is resumable (state in the bucket): if a session ends, Run All again with the same settings.
Each stage ends with `results_<stage>.zip` (aggregate, GitHub-safe) and `private_<stage>.zip` (your backup only) in the **Output** tab;
`"export"` writes `results_for_github.zip` + `private_backup.zip` for everything.

⚠️ Keep the notebook and its output **private**: demo cells show MIMIC images and the private zips hold patient-level data.
