if ACCOUNT == "A":
    # ---- GATE 1: CheXbert on 687 (impression / findings+impression) ----
    gpath = R.rp("gate", "chexbert.parquet"); GCB = None if FORCE_GATE else store.get_df(gpath)
    if GCB is None:
        tok, cb = R.load_chexbert("cuda:0")
        a = R.chexbert_label(G_IMP, tok, cb, "cuda:0"); b = R.chexbert_label(G_FULL, tok, cb, "cuda:0")
        GCB = pd.concat([pd.DataFrame(a, columns=[f"imp_{d}" for d in R.DISEASE_LABELS]), pd.DataFrame(b, columns=[f"full_{d}" for d in R.DISEASE_LABELS])], axis=1)
        GCB.insert(0, "study_id", RAD.index.to_numpy()); store.put_df(GCB, gpath)
        del cb; torch.cuda.empty_cache()
    print("CheXbert gate done:", GCB.shape)

else:
    print("account B: ei cell skip (account A kore)")
