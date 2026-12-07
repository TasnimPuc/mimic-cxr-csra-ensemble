# ===== 7) Final pipeline summary + save =====
def single_sel(r):     # best single-er out-of-fold-style study score (fold-mean, fitting nei)
    ys, sf = S["val"]["ys"], S["val"]["sfold"]; ps = pool(r["pv"], "val")
    return np.mean([map_auc(ys[sf == h], ps[sf == h])[0] for h in (True, False)])
rows = []
for st in ("noTTA", "TTA"):
    b = BEST_SINGLE[st]; r = R[(b, st)]
    rows.append(dict(pipeline=f"best single {b} {st} + mean-all study", cx=0, sel_study_mAP=single_sel(r), test_img_mAP=r["r_img"].ap.mean(),
                     test_study_mAP=r["r_std"].ap.mean(), test_study_AUC=r["r_std"].auc.mean()))
for st in ("noTTA", "TTA"):
    fns, tab, pick = FUSION[st]; f = FINAL[st]; ecx = SEARCH[st][1].set_index("variant").loc[f["variant"], "cx"] + 1
    for _, t in tab.iterrows():
        if t.fusion == pick or t.fusion.startswith("mean-all"):
            rows.append(dict(pipeline=f"{ENS_LAB[st]} + {t.fusion}", cx=ecx + t.cx, sel_study_mAP=t.sel_mAP, test_img_mAP=f["r_img"].ap.mean(),
                             test_study_mAP=t.test_mAP, test_study_AUC=t.test_AUC))
PIPE = pd.DataFrame(rows).drop_duplicates("pipeline")
print("===== FINAL PIPELINES (selection = val out-of-fold study mAP; test = report) =====")
print(PIPE.drop(columns="cx").round(4).to_string(index=False))
top = PIPE.sel_study_mAP.max()
best = PIPE[PIPE.sel_study_mAP >= top - TOL_SEL].sort_values(["cx", "sel_study_mAP"], ascending=[True, False]).iloc[0]
print(f"\nRECOMMENDED (val-e, {TOL_SEL}-er moddhe shobcheye shohoj): {best.pipeline}  ->  test study mAP {best.test_study_mAP:.4f}, AUC {best.test_study_AUC:.4f}")

out = dict(test_path=S["test"]["path"], test_study_id=S["test"]["study"], test_y_raw=S["test"]["y"], disease_labels=np.array(LABELS), members=np.array(NAMES))
for st in ("noTTA", "TTA"):
    f = FINAL[st]; out[f"ens_{st}_test_prob"] = f["pt"]; out[f"ens_{st}_val_prob"] = f["pv"]; out[f"ens_{st}_t_star"] = f["t"]
    out[f"ens_{st}_weights"] = np.asarray(f["W"]); out[f"ens_{st}_variant"] = np.array(f["variant"])
np.savez_compressed(f"{WORK_DIR}/ensemble_ft2_preds.npz", **out)
PIPE.to_csv(f"{WORK_DIR}/ensemble_ft2_pipelines.csv", index=False); SUMMARY.to_csv(f"{WORK_DIR}/ensemble_ft2_summary.csv", index=False)
for fn in ("ensemble_ft2_preds.npz", "ensemble_ft2_pipelines.csv", "ensemble_ft2_summary.csv"): bucket_upload(f"{WORK_DIR}/{fn}", f"checkpoints/ensemble_ft2/{fn}")
print("saved + pushed: checkpoints/ensemble_ft2/{ensemble_ft2_preds.npz, ensemble_ft2_pipelines.csv, ensemble_ft2_summary.csv}")
