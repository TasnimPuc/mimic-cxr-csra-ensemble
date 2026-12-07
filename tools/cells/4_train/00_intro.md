---
## 4 · Train one ensemble member @512 (EfficientNet-B4 or ConvNeXtV2-B)
`RUN = ["train"]` · GPU T4 × 2 · `MODEL="effb4"` on one account, `MODEL="convnextv2"` on another

If the session ends, Run All again: training resumes from the last 30-minute checkpoint.

| | |
|---|---|
| Labels | new MIMIC labels (`relabel_v1`); disagreement weight 0.5 from the second-best labeler; original CheXpert labels kept for the dual-label report |
| External data | VinDr-CXR train + NODE21, 15% of every epoch; VinDr aortic enlargement → Enlarged Cardiomediastinum; other external classes masked |
| Box attention | CSRA class-score maps, λ = 0.1 on VinDr + NODE21 positive boxes |
| Recipe | 512 px, strong GPU augmentation, CSRA head, pos_weight √(neg/pos) ≤ 15, uncertain mask, severity / age / sex auxiliary heads, DDP on 2 × T4, auto micro-batch, `torch.compile`, EMA 0.9999, cosine cycles with warm restarts, cap 100 epochs, patience 20 |
| Evaluation | selection on MIMIC val + calib; test with new / original / agreed labels; VinDr-CXR test (external); radiologist test, REFLACX, PE-severity |

Outputs go to `checkpoints/<model>_512_ft2/` and, at the end, to `results_<model>.zip` in the Output tab.
