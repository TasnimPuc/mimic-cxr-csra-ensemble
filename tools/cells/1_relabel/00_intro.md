---
## 1 · Relabelling: CheXbert + local LLM
`RUN = ["relabel"]` · GPU T4 × 2 · `ACCOUNT="A"` (+ `"B"` for extra LLM workers)

**Data use:** reports never leave Kaggle. CheXbert (`StanfordAIMI/RRG_scorers/chexbert.pth`) and the LLM (`Qwen/Qwen3-8B`, 4-bit) run locally on the GPU; only their *weights* are downloaded from Hugging Face.

1. **Gate (687 radiologist-labelled test studies):** CheXpert, NegBio, CheXbert (impression), CheXbert (findings + impression) and the LLM are compared with the radiologist labels by class-wise Cohen κ (Δκ vs CheXpert with 95% bootstrap CI). The best labeler is chosen per class; the LLM must beat the others by ≥ 0.02 κ.
2. **CheXbert on all of MIMIC** (~227k reports, both variants, ~30 min).
3. **LLM on all of MIMIC** - only for the classes it won, on reports that pass a keyword filter. Chunks are claimed through the bucket, one worker per GPU; a second account (`ACCOUNT = "B"`) can join.
4. **Assemble** → `relabel_v1/labels_study.parquet` (`st_` = new training label, `nb_` = second-best labeler for the disagreement weight, raw labeler columns).

Run account A with `ACCOUNT = "A"`; start account B only if the gate gives a class to the LLM.
