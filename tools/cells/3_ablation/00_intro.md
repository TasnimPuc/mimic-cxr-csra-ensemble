---
## 3 · Ablation round 4: new labels + VinDr/NODE21 + box attention (EfficientNet-B4, 512 px proxy)
`RUN = ["ablation"]` · GPU T4 × 2 · 2-3 accounts, a different `ACCOUNT` each

Fixed recipe from the earlier rounds: 512 px, strong GPU augmentation, CSRA head, disagreement weight 0.5, pos_weight ≤ 15, uncertain labels masked, 6-epoch cosine, EMA.
Proxy training set: 15% of the training patients (~52k images; plus VinDr train 13.4k + NODE21 4.4k in the external arms).

| Arm | What changes |
|---|---|
| `base` | original CheXpert / NegBio labels (reference) |
| `relabel`, `relabel_s2` | new labels (CheXbert + LLM for Pleural Other), seeds 1 / 2 |
| `rl_po_cb` | new labels, Pleural Other from CheXbert |
| `rl_ext` | + VinDr-CXR + NODE21 (classification only) |
| `rl_ext_box` | + box-attention loss λ = 0.1 |
| `rl_ext_box_l03` | λ = 0.3 |
| `rl_ext_box_ecm` | λ = 0.1 + VinDr aortic enlargement → Enlarged Cardiomediastinum (**chosen**) |

Selection sets only: MIMIC calib + val, REFLACX non-test (primary), VinDr and NODE21 10% hold-outs. The MIMIC test set, the radiologist test set, REFLACX test and VinDr test are never loaded.
Run on 2-3 accounts with a different `ACCOUNT` letter each; jobs are claimed through the bucket and resume after a session ends.
