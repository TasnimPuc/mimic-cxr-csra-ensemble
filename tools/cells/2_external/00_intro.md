---
## 2 · External data → 512 cache: VinDr-CXR + NODE21
`RUN = ["external"]` · CPU · `ACCOUNT="A"` and `"B"` in parallel

| Output in the bucket (`ext512/`) | Content |
|---|---|
| `vindr/shards_v2/*.tar` | 18,000 VinDr-CXR images, 512 px grayscale JPEG, 250 per shard (train + test) |
| `vindr/labels.parquet`, `boxes.parquet` | labels mapped to the 14 CheXpert classes (1 / 0 / −1 = masked) and boxes in 512 coordinates |
| `node21/shards/0000.tar`, `labels.parquet`, `boxes.parquet` | 4,882 NODE21 images, Lung Lesion label + nodule boxes, other classes masked |
| `labels_all.parquet`, `boxes_all.parquet`, `meta.json` | both datasets together (read by training) |

- **VinDr-CXR** (PhysioNet, credentialed): streamed file by file with HTTP basic auth (`PHYSIONET_USER` / `PHYSIONET_PASS`), DICOM → 512 JPEG → shard → bucket. If the Kaggle competition data `vinbigdata-chest-xray-abnormalities-detection` is attached, local DICOMs are used instead.
- **NODE21** (Zenodo, open): original (uncropped) version, read straight from the zip.
- Preprocessing is identical to the MIMIC cache: MONOCHROME1 inversion → min-max → histogram equalisation → 512 × 512 bicubic → JPEG q90.

Run `ACCOUNT = "A"` (NODE21 + VinDr) and `ACCOUNT = "B"` (VinDr only) in parallel; re-run to resume.
⚠️ VinDr-CXR (PhysioNet DUA) and NODE21 (CC BY-NC-ND) are research-only: keep them in the private bucket, never in a public dataset or notebook output.
