# ---- RESULT (je kono account, shob/kichu arm shesh hole) ----
print(C.job_status(store).to_string(index=False))
print("\n################ SUMMARY (final epoch, EMA) ################")
SUM = C.decide(store)
OUT = {}
for sname, pref, ref, tag in [("reflacx", "g", C.REF_NEW, "REFLACX non-test (radiologist) vs relabel"),
                              ("mimic", "n", C.REF_NEW, "MIMIC calib+val, NOTUN label vs relabel"),
                              ("vindr", "n", C.REF_NEW, "VinDr holdout vs relabel (ext arm-er jonno in-distribution)"),
                              ("node21", "n", C.REF_NEW, "NODE21 holdout vs relabel (ext arm-er jonno in-distribution)"),
                              ("reflacx", "g", C.REF_OLD, "REFLACX non-test vs base (old label)"),
                              ("mimic", "o", C.REF_OLD, "MIMIC calib+val, PURONO label vs base")]:
    print(f"\n################ {tag} ################")
    t = C.aggregate(store, sname, pref, ref, B=1000)
    if t is not None:
        print(t.round(4).to_string(index=False)); OUT[f"{sname}_{pref}_vs_{ref[0]}"] = t
for k, t in OUT.items():
    t.to_csv(f"{C.WORK}/abl4_{k}.csv", index=False); store.upload(f"{C.WORK}/abl4_{k}.csv", f"{C.ABL}/results/{k}.csv")
if len(SUM): SUM.to_csv(f"{C.WORK}/abl4_summary.csv", index=False); store.upload(f"{C.WORK}/abl4_summary.csv", f"{C.ABL}/results/summary.csv")
# sig5 YES = mAP5 gain-er 95% CI > 0 (paired bootstrap, patient/image group); NEG = CI < 0
