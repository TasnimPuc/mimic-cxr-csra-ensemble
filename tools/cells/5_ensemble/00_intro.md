---
## 5 · Final ensemble + gold evaluation
`RUN = ["ensemble"]` · CPU · after both members

Input: `ens_inputs_<tag>.npz` of each member (`checkpoints/<model>_512_ft2/`) - uncalibrated val, calib and test logits for every TTA view, labels and image paths.

- **Selection only on val + calib** (weights, ensemble variant, thresholds, view fusion); the test set is only reported. When a fitted option is not better than the simple one by ≥ 0.001, the simple one is kept.
- Ensemble variants: equal logit / equal probability / fitted global and per-class weights; member subsets; pair ensembles.
- Diversity and leave-one-out, patient-level paired bootstrap, study-level view fusion, threshold variants.
- Gold evaluation: radiologist-labelled test (report-based), REFLACX (image-based, 5 radiologists; all / test only / leakage check), PE-severity, VinDr-CXR external test, Stage-2 vs final ensemble, label ceiling and REFLACX inter-reader agreement.

Outputs: `checkpoints/ensemble_ft2/` (bucket, if writable) and `results_ensemble.zip` / `private_ensemble.zip` in the Output tab.
