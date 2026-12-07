# ===== 14) LABEL-er SHIMA (paper): low-AP class -- REPORT label vs IMAGE-dekha radiologist (REFLACX), VIEW onujayi; AP + AUC =====
# low-AP class = ensemble test AP (notun label) < LOW_AP  + target-5. κ(report label, image gold) kom hole label-i model-er AP-r upore cap.
LOW_AP, CERT, B_ = 0.35, 4, 1000
ap_t, auc_t = per_class(S["test"]["y"], FINAL[GST]["pt"])
LOW = list(dict.fromkeys(T5 + [LABELS[c] for c in range(C) if np.isfinite(ap_t[c]) and ap_t[c] < LOW_AP and LABELS[c] != "No Finding"]))
print("low-AP class:", {d: round(float(ap_t[LABELS.index(d)]), 3) for d in LOW})
mr = gmeta("reflacx"); pe_ = probs("reflacx")["ENSEMBLE"]; Gr = pd.read_parquet(f"{FC.WORK}/gold_reflacx.parquet").set_index("dicom_id").reindex(mr["dicom"])
VIEWS = {"ALL": np.ones(len(mr["dicom"]), bool), "AP": mr["view"] == "AP", "PA": mr["view"] == "PA"}
def _kappa(a, b): return cohen_kappa_score(a, b) if len(a) and len(np.unique(a)) > 1 and len(np.unique(b)) > 1 else np.nan
rows = []
for d in LOW:
    c = LABELS.index(d); col = f"g{CERT}_{d}"
    if col not in Gr: rows.append(dict(cls=d, view="-", note="REFLACX-e ei label nei")); continue
    g = Gr[col].to_numpy()
    for v, vm in VIEWS.items():
        ok = vm & ~np.isnan(g); yy = g[ok].astype(int); r = dict(cls=d, view=v, n=int(ok.sum()), gold_pos=int(yy.sum()))
        for lab, arr in (("old", mr["ost"]), ("new", mr["st"])):
            lv = arr[ok, c]; k = lv != -1; r[f"{lab}_label+"] = int((lv[k] == 1).sum())
            r[f"κ {lab}-report vs gold"] = _kappa((lv[k] == 1).astype(int), yy[k])
        if 0 < yy.sum() < len(yy):
            s = pe_[ok, c]; subj = mr["subject"][ok]; ap = FC.boot_ci(yy, s, subj, FC._ap, B_); au = FC.boot_ci(yy, s, subj, FC._auc, B_)
            r.update({"prev": yy.mean(), "AP gold [CI]": FC.fmt(ap), "AUC gold [CI]": FC.fmt(au), "lift": ap[0] / yy.mean()})
            lv = mr["st"][ok, c]; k = lv != -1; yr = (lv[k] == 1).astype(int)
            if 0 < yr.sum() < k.sum(): r["AP vs report(new)"] = FC._ap(yr, s[k]); r["AUC vs report(new)"] = FC._auc(yr, s[k])
        rows.append(r)
LIMIT_RFX = pd.DataFrame(rows)
print(f"\n===== A. REFLACX (image-dekha radiologist, certainty >= {CERT}) -- report label-er sathe mil (κ) + ensemble AP/AUC, view onujayi =====")
print(LIMIT_RFX.round(3).to_string(index=False))
rows = []
e = S["test"]; pt = FINAL[GST]["pt"]
for d in LOW:
    c = LABELS.index(d)
    for v in ("ALL", "AP", "PA", "LATERAL"):
        vm = np.ones(len(e["view"]), bool) if v == "ALL" else (np.isin(e["view"], ["LATERAL", "LL"]) if v == "LATERAL" else e["view"] == v)
        r = dict(cls=d, view=v, images=int(vm.sum()))
        for lab, Y in (("new", e["y"]), ("old", e["y_old"])):
            m = vm & (Y[:, c] >= 0); yy = (Y[m, c] >= 0.5).astype(int); r[f"pos_{lab}"] = int(yy.sum())
            if 0 < yy.sum() < len(yy):
                ap = FC.boot_ci(yy, pt[m, c], e["patient"][m], FC._ap, B_); r[f"AP_{lab} [CI]"] = FC.fmt(ap); r[f"AUC_{lab}"] = FC._auc(yy, pt[m, c]); r[f"prev_{lab}"] = yy.mean()
        rows.append(r)
LIMIT_TEST = pd.DataFrame(rows)
print("\n===== B. MIMIC test (report label) -- view onujayi ensemble AP [CI] / AUC (notun + purono label) =====")
print(LIMIT_TEST.round(3).to_string(index=False))
print("\npora: κ(report, image gold) ~0.1 ar AUC (gold) > AP-r prevalence lift -> model image-e signal pay, kintu report label shei signal-er sathe mele na -> AP-r shima label-e, model-e na.")
GOLD["label_limit_reflacx"] = LIMIT_RFX; GOLD["label_limit_test_view"] = LIMIT_TEST
for k in ("label_limit_reflacx", "label_limit_test_view"):
    fn = f"ensemble_ft2_{k}.csv"; GOLD[k].to_csv(f"{WORK_DIR}/{fn}", index=False); bucket_upload(f"{WORK_DIR}/{fn}", f"checkpoints/ensemble_ft2/{fn}")
