---
## 0 · Split + 512 cache
`RUN = ["split"]` · CPU · once

1. Builds `fulltrain_v1/split/split.parquet` from MIMIC-CXR-JPG 2.1.0: CheXpert + NegBio labels, metadata, age/sex and a severity regex over every report.
2. Downloads the REFLACX metadata (phases 1-3) and the PE-severity CSV from PhysioNet (Kaggle secrets `PHYSIONET_USER` / `PHYSIONET_PASS`).
3. Roles: `train` | `calib` (5% of training patients, used only for threshold / TTA / checkpoint selection) | `gold` (images of REFLACX and PE-severity studies are removed from training) | `val` | `test`.
4. Completes the 512 × 512 grayscale cache (`cache512/shards/*.tar`, ~18 GB, 5,000 images per shard) and checks that every split image is covered.

`cache512/manifest.parquet` must already be in the bucket (it lists the shard of every image).
