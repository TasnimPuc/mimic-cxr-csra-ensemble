if ACCOUNT == "A":
    # ---- GATE TABLE + class-wise choice ----
    def as_df(df, pre):
        x = df.set_index("study_id"); return pd.DataFrame({d: x[f"{pre}{d}"] for d in R.DISEASE_LABELS if f"{pre}{d}" in x})
    llm_df = GLM.set_index("study_id")[R.DIS13].copy(); llm_df["No Finding"] = R.nofinding_rule({d: llm_df[d].to_numpy() for d in R.DIS13})
    CAND = {"chexpert": CHX, "negbio": NB, "chexbert_imp": as_df(GCB, "imp_"), "chexbert_full": as_df(GCB, "full_"), "llm_full": llm_df}
    GT = R.gate_table(RAD, CAND, B=1000)
    names = list(CAND)
    show = ["disease", "target", "n", "pos_rad"] + [f"k_{k}" for k in names] + [f"dk_{k}_CI" for k in names if k != "chexpert"]
    print("===== Cohen kappa vs radiologist (binary: pos vs rest, radiologist -1 bad) =====")
    print(GT[show].round(3).to_string(index=False))
    print("\n===== positive F1 =====")
    print(GT[["disease", "target"] + [f"f1_{k}" for k in names]].round(3).to_string(index=False))
    print("\n===== positive count / uncertain count (labeler) =====")
    print(GT[["disease", "pos_rad"] + [f"npos_{k}" for k in names] + [f"unc_{k}" for k in names]].to_string(index=False))
    CHOICE = R.choose(GT, names); CHOICE.update(OVERRIDE)
    RANK = {r.disease: sorted(names, key=lambda k: -np.nan_to_num(getattr(r, f"k_{k}"), nan=-9)) for r in GT.itertuples()}
    t5 = GT[GT.target == "*"]
    print("\nCHOICE:", CHOICE)
    for k in names: print(f"  mean kappa {k:14s}: all {GT[f'k_{k}'].mean():.3f} | target-5 {t5[f'k_{k}'].mean():.3f}")
    chosen_k5 = np.mean([GT.set_index("disease").loc[d, f"k_{CHOICE[d]}"] for d in R.TARGET5])
    print(f"  CHOSEN target-5 kappa {chosen_k5:.3f} vs CheXpert {t5.k_chexpert.mean():.3f}  -> relabel arm {'LAGBE (gain >= 0.03)' if chosen_k5 - t5.k_chexpert.mean() >= 0.03 else 'gain choto -- relabel arm-e labh kom hobe'}")
    GT.to_csv(f"{R.WORK}/gate.csv", index=False); store.upload(f"{R.WORK}/gate.csv", R.rp("gate.csv"))
    store.write_json(R.rp("choice.json"), dict(choice=CHOICE, rank=RANK, override=OVERRIDE))
    LLM_CLASSES = sorted({d for d, v in CHOICE.items() if v == "llm_full" and d != "No Finding"})
    print("LLM full relabel lagbe:", LLM_CLASSES or "NA (LLM kono class-e jite ni)")

else:
    print("account B: ei cell skip (account A kore)")
