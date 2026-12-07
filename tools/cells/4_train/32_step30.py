C.save_ens_inputs(store, S, TTA, TH)
C.save_calibrated(store, TH, TTA, WEIGHTS)                 # v3-er best_calibrated (threshold bias-e)
import pandas as pd
for k, t in {"summary": SUMM, "tta_compare": TTA_CMP, "gold_radtest": G_RAD, "gold_reflacx": G_RFX, "gold_reflacx_testonly": G_RFX_T, "gold_reflacx_nontest": G_RFX_N, "gold_pe": G_PE["model"], "dual_label": DUAL, "vindr_test": VINDR}.items():
    fn = f"{C.WORK}/{C.TAG}_{k}.csv"; t.to_csv(fn, index=False); store.upload(fn, f"{C.CKPT}/results/{k}.csv")
print("results pushed ->", f"{C.CKPT}/results/")
