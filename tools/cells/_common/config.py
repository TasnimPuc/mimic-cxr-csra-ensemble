# ===================== CONFIG: change only this cell, then Save & Run All =====================
RUN = ["export"]          # stages for THIS session, in order (see the table above):
                          #   "split", "relabel", "external", "ablation", "train", "ensemble", "export"
ACCOUNT = "A"             # relabel / external / ablation: a different letter on each parallel Kaggle account
MODEL = "effb4"           # train: "effb4" | "convnextv2"

GCS_PROJECT = "mimic-cxr-training"     # your GCP project
BUCKET = "mimic-384-backup-2026"       # your private bucket (never make it public)
LOCAL_STORE = ""          # "" = use the bucket | "auto" = your own files attached as PRIVATE Kaggle dataset(s) (no GCP needed;
                          #   any folder layout, files are recognised by name) | or a path under /kaggle/input
STOP_ON_ERROR = True      # False = a failing cell (e.g. a missing optional file) is reported and Run All continues

# relabel
FORCE_GATE = False        # True = re-run the labeler gate even if it is already in the bucket
OVERRIDE = {}             # manual labeler choice after the gate, e.g. {"Fracture": "chexbert_full"}
LLM_BS = 16
# external
DO_NODE21 = ACCOUNT == "A"
# train
WEIGHTS = "best"          # weights to analyse: "best" (best val + calib mAP) | "final" (last-epoch EMA)
PATIENCE = 20             # epochs without meaningful gain before stopping (lower = less GPU quota)
EXT_FRAC = 0.15           # share of external (VinDr + NODE21) images in every epoch
EPOCH1_GATE = True        # stop if val mAP < 0.33 or AUC < 0.78 after epoch 1 (catches setup errors)
# export
INCLUDE_PRIVATE = True    # private_backup.zip: predictions + label tables (your own backup, never commit)
INCLUDE_WEIGHTS = True    # + best.pt / best_calibrated.pt of both members (private zip only)
EXTRA_PRIVATE = []        # more bucket folders to back up, e.g. ["checkpoints/effb4_512_csra_ft1/", "thesis/"]

STAGES = ["split", "relabel", "external", "ablation", "train", "ensemble", "export"]
assert set(RUN) <= set(STAGES), f"unknown stage in RUN: {set(RUN) - set(STAGES)}"
assert MODEL in ("effb4", "convnextv2"), "the final ensemble uses effb4 + convnextv2"
import os
os.environ.update(CXR_GCS_PROJECT=GCS_PROJECT, CXR_BUCKET=BUCKET, FT_MODEL=MODEL, FT_GATE="1" if EPOCH1_GATE else "0",
                  FT_PATIENCE=str(PATIENCE), FT_EXT_FRAC=str(EXT_FRAC))
print("RUN:", RUN, "| ACCOUNT:", ACCOUNT, "| MODEL:", MODEL)
